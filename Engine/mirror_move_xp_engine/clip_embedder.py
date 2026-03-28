"""CLIP-based semantic tile classification using text prompts.

Strategy (text-guided, NOT image-to-image):
  1. Compute image embeddings for every tileset tile (once, cached to disk).
  2. Compute text embeddings for a fixed set of semantic category prompts
     (once per process — trivially fast).
  3. Assign each candidate tile to the best-matching text category via
     cosine similarity → tile_semantic_labels[i] = category_index.
  4. At match time, the k-means cluster label for each screenshot cell is
     mapped to the closest text category using the cluster centroid image.
     Candidates in the wrong category receive a configurable penalty.

This uses CLIP in its strongest zero-shot classification mode (cross-modal
text ↔ image) rather than pixel-art image ↔ pixel-art image similarity,
which performs poorly because the model was trained on natural photographs.
"""

from __future__ import annotations

import hashlib
import logging
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np
from PIL import Image

if TYPE_CHECKING:
    import torch as _torch

logger = logging.getLogger(__name__)

_CACHE_DIR = Path.home() / ".mirror_move_xp" / "clip_cache"
_EMBED_DIM = 512          # openai/clip-vit-base-patch32
_CLIP_INPUT_SIZE = 224
_MODEL_ID = "openai/clip-vit-base-patch32"

# Semantic categories used to classify both tiles and screenshot regions.
# Keep prompts short and unambiguous — CLIP tokenises up to 77 tokens.
SEMANTIC_PROMPTS: list[str] = [
    "pixel art grass ground",
    "pixel art blue water lake",
    "pixel art dark green tree forest",
    "pixel art dirt path road",
    "pixel art sand ground",
    "pixel art brick stone building wall",
    "pixel art roof top of building",
    "pixel art rock mountain cliff",
    "pixel art flowers plants decoration",
    "pixel art fence border",
    "pixel art gray concrete pavement",
    "pixel art shadow dark floor",
]
N_CATEGORIES = len(SEMANTIC_PROMPTS)

_model = None
_processor = None
_text_embeddings: np.ndarray | None = None   # (N_CATEGORIES, 512), L2-normalised


def _patch_stderr() -> None:
    """Prevent tqdm / transformers from crashing on an invalid Windows stderr handle."""
    os.environ.setdefault("TQDM_DISABLE", "1")
    os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
    try:
        if sys.stderr is not None:
            sys.stderr.flush()
    except OSError:
        sys.stderr = open(os.devnull, "w")  # noqa: WPS515


def _load_model():
    global _model, _processor
    if _model is not None:
        return _model, _processor

    _patch_stderr()

    try:
        from transformers import CLIPModel, CLIPProcessor
        import torch  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "CLIP requires 'transformers' and 'torch'. "
            "Install: pip install transformers torch"
        ) from exc

    logger.info("Loading CLIP model %s …", _MODEL_ID)
    _processor = CLIPProcessor.from_pretrained(_MODEL_ID)
    _model = CLIPModel.from_pretrained(_MODEL_ID)
    _model.eval()
    logger.info("CLIP model loaded.")
    return _model, _processor


def _get_text_embeddings() -> np.ndarray:
    """Return cached (N_CATEGORIES, 512) L2-normalised text embeddings."""
    global _text_embeddings
    if _text_embeddings is not None:
        return _text_embeddings

    import torch
    model, processor = _load_model()
    logger.info("Computing text embeddings for %d semantic categories …", N_CATEGORIES)
    inputs = processor(text=SEMANTIC_PROMPTS, return_tensors="pt", padding=True)
    with torch.no_grad():
        # transformers v5: get_text_features() may return a model-output object
        # instead of a Tensor.  Call text_model + text_projection directly.
        text_out = model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
        )
        pooled = text_out.pooler_output
        if pooled is None:
            pooled = text_out.last_hidden_state[:, 0, :]
        feats = model.text_projection(pooled)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    _text_embeddings = feats.cpu().numpy().astype(np.float32)
    return _text_embeddings


def _tile_to_pil(tile_bgr: np.ndarray) -> Image.Image:
    rgb = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    return pil.resize((_CLIP_INPUT_SIZE, _CLIP_INPUT_SIZE), Image.NEAREST)


def _embed_images_batch(images_bgr: np.ndarray, batch_size: int = 64) -> np.ndarray:
    """L2-normalised CLIP image embeddings, shape (N, 512)."""
    import torch
    model, processor = _load_model()
    n = len(images_bgr)
    embeddings = np.zeros((n, _EMBED_DIM), dtype=np.float32)
    pils = [_tile_to_pil(images_bgr[i]) for i in range(n)]
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch = pils[start : start + batch_size]
            inputs = processor(images=batch, return_tensors="pt", padding=True)
            pixel_values = inputs["pixel_values"]
            vision_out = model.vision_model(pixel_values=pixel_values)
            feats = model.visual_projection(vision_out.pooler_output)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            embeddings[start : start + len(batch)] = feats.cpu().numpy()
    return embeddings


# ── Public API ────────────────────────────────────────────────────────────────

def load_or_compute_tile_semantic_labels(
    tileset_path: str,
    tiles_bgr: np.ndarray,
) -> np.ndarray:
    """Return integer semantic category label for each candidate tile, shape (N,).

    Uses cached embeddings keyed to the tileset file hash.  First call per
    unique tileset may take 10–30 s; subsequent calls load from disk instantly.
    """
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)

    with open(tileset_path, "rb") as fh:
        file_hash = hashlib.md5(fh.read()).hexdigest()[:12]
    emb_path   = _CACHE_DIR / f"tileset_{file_hash}_emb.npy"
    label_path = _CACHE_DIR / f"tileset_{file_hash}_labels.npy"

    # Load cached labels if embeddings haven't changed category count.
    if label_path.exists() and emb_path.exists():
        labels = np.load(str(label_path))
        if labels.shape == (len(tiles_bgr),):
            logger.info("Loaded cached CLIP tile semantic labels from %s", label_path)
            return labels.astype(np.int32)

    logger.info("Computing CLIP image embeddings for %d tiles …", len(tiles_bgr))
    tile_embs = _embed_images_batch(tiles_bgr)           # (N, 512)
    np.save(str(emb_path), tile_embs)

    text_embs = _get_text_embeddings()                   # (C, 512)
    # cosine similarity: tile_embs @ text_embs.T → (N, C)
    sims = tile_embs @ text_embs.T
    labels = np.argmax(sims, axis=1).astype(np.int32)
    np.save(str(label_path), labels)
    logger.info(
        "Tile semantic labels computed. Category distribution: %s",
        {SEMANTIC_PROMPTS[i]: int((labels == i).sum()) for i in range(N_CATEGORIES)},
    )
    return labels


def classify_cluster_centers(cluster_image_samples: list[np.ndarray]) -> np.ndarray:
    """Assign each k-means cluster to a semantic category using one representative cell.

    `cluster_image_samples[k]` is a BGR tile image for cluster k.
    Returns integer category labels, shape (k,).
    """
    if not cluster_image_samples:
        return np.array([], dtype=np.int32)
    imgs = np.stack(cluster_image_samples, axis=0)       # (k, H, W, 3)
    embs = _embed_images_batch(imgs)                     # (k, 512)
    text_embs = _get_text_embeddings()                   # (C, 512)
    sims = embs @ text_embs.T                            # (k, C)
    return np.argmax(sims, axis=1).astype(np.int32)
