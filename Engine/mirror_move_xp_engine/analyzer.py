from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from numba import njit

logger = logging.getLogger(__name__)

from .autotiles_xp import (
    build_autotile_candidates,
    discover_autotile_basenames_from_dir,
    read_autotile_basenames,
)
from .grid_infer import (
    extract_cells_bgr,
    infer_screenshot_tile_grid_from_bgr,
    resize_cells_to_match,
)
from .layer_solver import smooth_layer, solve_layers
from .clip_embedder import classify_cluster_centers, load_or_compute_tile_semantic_labels
from .terrain_priors import load_priors, load_priors_for_tileset, priors_cache_path
from .tileset_metadata import (
    TAG_ROOF_LIKE,
    TAG_TREE_LIKE,
    load_tileset_tag_map,
)

TILE_SIZE = 32
XP_TILESET_BASE_ID = 384
MAX_AUTOTILE_SLOTS = 7
# Re-rank the MAE shortlist in Lab space — closer to human perception than raw BGR.
_REFINE_K = 80
# Structural terms (disambiguate similar average colors).
_GRAD_HIST_BINS = 8
_GRAD_HIST_W = 8.0
_NCC_W = 10.5
_EDGE_ALIGN_W = 12.0
# ICM 2nd pass: nudge toward candidates that look like already-placed neighbors.
_ICM_NEIGHBOR_W = 0.065
_MATCH_PASSES = 4
_REFINE_BGR_WEIGHT = 0.55
_REFINE_LAB_WEIGHT = 0.45
# HSV hue/sat/val color distance — hue wraps around [0,180].
_HSV_DISTANCE_W = 0.032
# K-means color-region clustering: soft nudge — don't hard-block cross-cluster tiles.
_REGION_CLUSTER_K = 12
_REGION_CLUSTER_W = 7.0
# Vertical object continuation: prefer tile directly below previous in tileset sheet.
_VERTICAL_CONT_STRONG_SCREEN = 52.0
_VERTICAL_WEIGHT_STRONG = 0.14
_VERTICAL_WEIGHT_WEAK = 0.048
# Soft sheet-position bonus (always applied when continuation tile is in shortlist).
_SHEET_BONUS_EXACT = 8.0
_SHEET_BONUS_ADJ_COL = 3.0
# Strong forced-continuation bonus: when the two screenshot rows look very similar
# (same object), drag the ideal next-row tile to the top regardless of raw color match.
_SHEET_BONUS_STRONG_COHERENCE = 55.0
_SHEET_STRONG_COHERENCE_THRESH = 30.0
# Roof-under-foliage suppression.
_FOLIAGE_STRIPY_MAX = 0.56
_ROOF_STRIPY_THRESHOLD = 0.52
_ROOF_UNDER_FOLIAGE_W = 0.42
_ROOF_SCREEN_COHERENCE_MAX = 68.0
_ROOF_LIKENESS_EXPONENT = 1.22
# Metadata hard penalty: tree above, roof candidate below.
_META_TREE_TO_ROOF_PENALTY = 14.0
# CLIP text-guided semantic category gate penalty.
# Soft nudge — full strength would override good pixel matches in ambiguous town tiles.
_CLIP_CATEGORY_W = 9.0
# LBP texture descriptor weight.
_LBP_W = 6.0
_LBP_BINS = 10
# Learned map statistics (build_terrain_priors.py): transition log-likelihood bonuses.
_PRIOR_W_RIGHT = 2.8
_PRIOR_W_DOWN = 1.6


def _bgr_tiles_to_lab(tiles_bgr: np.ndarray) -> np.ndarray:
    n, h, w, c = tiles_bgr.shape
    flat = tiles_bgr.reshape(n * h, w, c)
    lab = cv2.cvtColor(flat, cv2.COLOR_BGR2LAB)
    return lab.reshape(n, h, w, c)


def _shortlist_indices(errors: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k smallest MAE values (sorted by MAE)."""
    n = len(errors)
    if n <= k:
        return np.argsort(errors)
    part = np.argpartition(errors, k - 1)[:k]
    order = np.argsort(errors[part])
    return part[order]


def _refine_scores(
    cell_lab: np.ndarray,
    candidates_lab: np.ndarray,
    shortlist: np.ndarray,
    errors_bgr: np.ndarray,
) -> np.ndarray:
    sub_bgr = errors_bgr[shortlist]
    delta = np.abs(candidates_lab[shortlist].astype(np.float32) - cell_lab.astype(np.float32))
    sub_lab = delta.mean(axis=(1, 2, 3))
    return _REFINE_BGR_WEIGHT * sub_bgr + _REFINE_LAB_WEIGHT * sub_lab


@dataclass
class AnalyzerOutput:
    width: int
    height: int
    layers: list[list[int]]
    confidence: list[float]
    preview_path: str
    source_tile_px: int
    grid_offset_x: int
    grid_offset_y: int


def _crop_to_grid(image: np.ndarray, tile_size: int = TILE_SIZE) -> np.ndarray:
    # XP maps are tile-based. We trim partial edges so math stays exact.
    height, width = image.shape[:2]
    grid_width = width - (width % tile_size)
    grid_height = height - (height % tile_size)
    return image[:grid_height, :grid_width]


def _slice_tiles(image: np.ndarray, tile_size: int = TILE_SIZE) -> np.ndarray:
    # Convert raw image into [rows, cols, tile_h, tile_w, channels].
    height, width = image.shape[:2]
    tile_rows = height // tile_size
    tile_cols = width // tile_size
    tiles = (
        image.reshape(tile_rows, tile_size, tile_cols, tile_size, image.shape[2])
        .swapaxes(1, 2)
        .copy()
    )
    return tiles


def _tileset_candidates(
    tileset_img: np.ndarray,
    tile_size: int = TILE_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tileset = _crop_to_grid(tileset_img, tile_size=tile_size)
    if tileset.size == 0:
        raise ValueError("Tileset could not be cropped to a valid 32x32 grid.")
    raw_tiles = _slice_tiles(tileset, tile_size=tile_size).reshape(-1, tile_size, tile_size, tileset.shape[2])

    if tileset.shape[2] == 4:
        rgb_tiles = raw_tiles[:, :, :, :3]
        alpha = raw_tiles[:, :, :, 3]
    else:
        rgb_tiles = raw_tiles[:, :, :, :3]
        alpha = np.full((len(raw_tiles), tile_size, tile_size), 255, dtype=np.uint8)

    # XP tile IDs for regular tileset pages start at 384.
    xp_tile_ids = np.arange(XP_TILESET_BASE_ID, XP_TILESET_BASE_ID + len(rgb_tiles), dtype=np.int32)
    return rgb_tiles, alpha, xp_tile_ids


@njit(cache=True)
def _mae_numba(candidates_flat: np.ndarray, cell_flat: np.ndarray) -> np.ndarray:
    # Numba-compiled mean absolute error for faster tile scoring.
    rows = candidates_flat.shape[0]
    cols = candidates_flat.shape[1]
    out = np.empty(rows, dtype=np.float32)
    for i in range(rows):
        total = 0.0
        for j in range(cols):
            total += abs(candidates_flat[i, j] - cell_flat[j])
        out[i] = total / cols
    return out


def _build_feature_matrix(candidates: np.ndarray) -> np.ndarray:
    return candidates.reshape(candidates.shape[0], -1).astype(np.float32)


def _gradient_hist_vec(tile_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    hist, _ = np.histogram(mag.ravel(), bins=_GRAD_HIST_BINS, range=(0.0, 400.0))
    h = hist.astype(np.float32)
    return h / (h.sum() + 1e-9)


def _precompute_grad_hists(candidate_rgb: np.ndarray) -> np.ndarray:
    n = len(candidate_rgb)
    out = np.zeros((n, _GRAD_HIST_BINS), dtype=np.float32)
    for i in range(n):
        out[i] = _gradient_hist_vec(candidate_rgb[i])
    return out


def _precompute_candidate_edges(candidate_rgb: np.ndarray) -> np.ndarray:
    n = len(candidate_rgb)
    out = np.zeros((n, TILE_SIZE, TILE_SIZE), dtype=np.float32)
    for i in range(n):
        g = cv2.cvtColor(candidate_rgb[i], cv2.COLOR_BGR2GRAY)
        out[i] = cv2.Canny(g, 50, 120).astype(np.float32) * (1.0 / 255.0)
    return out


def _ncc_shortlist_penalty(
    cell_bgr: np.ndarray, candidate_rgb: np.ndarray, shortlist: np.ndarray
) -> np.ndarray:
    """1 - Pearson correlation per candidate; higher = worse."""
    c = cell_bgr.reshape(-1).astype(np.float32)
    c = c - np.mean(c)
    nc = float(np.linalg.norm(c)) + 1e-6
    sub = candidate_rgb[shortlist].reshape(len(shortlist), -1).astype(np.float32)
    sub = sub - np.mean(sub, axis=1, keepdims=True)
    nt = np.linalg.norm(sub, axis=1) + 1e-6
    corr = np.sum(sub * c, axis=1) / (nc * nt)
    corr = np.clip(corr, -1.0, 1.0)
    return (1.0 - corr).astype(np.float32)


def _lbp_hist(tile_bgr: np.ndarray, bins: int = _LBP_BINS) -> np.ndarray:
    """Uniform Local Binary Pattern histogram — captures texture type (smooth vs.
    striated vs. dotted) independent of colour, great for pixel art."""
    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY).astype(np.uint8)
    h, w = gray.shape
    # 3x3 LBP: compare each pixel to its 8 neighbours.
    lbp = np.zeros((h - 2, w - 2), dtype=np.uint8)
    centre = gray[1:-1, 1:-1]
    offsets = [(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]
    for bit, (dy, dx) in enumerate(offsets):
        neighbour = gray[1 + dy : h - 1 + dy, 1 + dx : w - 1 + dx]
        lbp |= ((neighbour >= centre).astype(np.uint8) << bit)
    hist, _ = np.histogram(lbp.ravel(), bins=bins, range=(0, 256))
    h = hist.astype(np.float32)
    return h / (h.sum() + 1e-9)


def _precompute_lbp_hists(candidate_rgb: np.ndarray, bins: int = _LBP_BINS) -> np.ndarray:
    n = len(candidate_rgb)
    out = np.zeros((n, bins), dtype=np.float32)
    for i in range(n):
        out[i] = _lbp_hist(candidate_rgb[i], bins=bins)
    return out


def _precompute_candidate_hsv_means(candidate_rgb: np.ndarray) -> np.ndarray:
    """HSV mean for each candidate tile: (n, 3) — H in [0,180], S/V in [0,255]."""
    n = len(candidate_rgb)
    out = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        hsv = cv2.cvtColor(candidate_rgb[i], cv2.COLOR_BGR2HSV).astype(np.float32)
        out[i] = hsv.reshape(-1, 3).mean(axis=0)
    return out


def _hsv_distance_batch(
    cell_hsv_mean: np.ndarray,
    candidate_hsv_means: np.ndarray,
    shortlist: np.ndarray,
) -> np.ndarray:
    """Weighted HSV distance between one cell and shortlisted candidates."""
    sub = candidate_hsv_means[shortlist]
    dh = np.minimum(
        np.abs(sub[:, 0] - cell_hsv_mean[0]),
        180.0 - np.abs(sub[:, 0] - cell_hsv_mean[0]),
    )
    ds = np.abs(sub[:, 1] - cell_hsv_mean[1])
    dv = np.abs(sub[:, 2] - cell_hsv_mean[2])
    return (2.0 * dh + ds + 0.8 * dv).astype(np.float32)


def _cluster_screenshot_cells(
    flattened_cells: list | np.ndarray, k: int = 8
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """K-means in HSV-mean space.

    Returns (labels per cell, cluster centers, per-cell HSV means). The means
    matrix is reused for medoid picking so CLIP sees a representative cell per
    cluster, not an arbitrary first cell in scan order.
    """
    n = len(flattened_cells)
    means = np.zeros((n, 3), dtype=np.float32)
    for i, cell in enumerate(flattened_cells):
        hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV).astype(np.float32)
        means[i] = hsv.reshape(-1, 3).mean(axis=0)
    means = np.ascontiguousarray(means, dtype=np.float32)
    k = min(k, n)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, centers = cv2.kmeans(means, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
    return (
        labels.ravel().astype(np.int32),
        np.ascontiguousarray(centers, dtype=np.float32),
        means,
    )


def _cluster_medoid_indices(
    cell_labels: np.ndarray,
    cluster_centers: np.ndarray,
    cell_hsv_means: np.ndarray,
    n_clusters: int,
) -> list[int]:
    """Per cluster, index of the cell whose HSV mean is closest to the k-means center."""
    out: list[int] = []
    for k in range(n_clusters):
        idxs = np.where(cell_labels == k)[0]
        if len(idxs) == 0:
            out.append(0)
            continue
        c = cluster_centers[k]
        best_idx = int(idxs[0])
        best_d = 1e18
        for j in idxs:
            m = cell_hsv_means[j]
            dh = np.minimum(
                np.abs(m[0] - c[0]),
                180.0 - np.abs(m[0] - c[0]),
            )
            ds = np.abs(m[1] - c[1])
            dv = np.abs(m[2] - c[2])
            d = float(2.0 * dh + ds + 0.8 * dv)
            if d < best_d:
                best_d = d
                best_idx = int(j)
        out.append(best_idx)
    return out


def _assign_candidate_clusters(
    candidate_rgb: np.ndarray, centers: np.ndarray
) -> np.ndarray:
    """Map each candidate to its nearest cluster center by HSV mean distance."""
    means = np.zeros((len(candidate_rgb), 3), dtype=np.float32)
    for i in range(len(candidate_rgb)):
        hsv = cv2.cvtColor(candidate_rgb[i], cv2.COLOR_BGR2HSV).astype(np.float32)
        means[i] = hsv.reshape(-1, 3).mean(axis=0)
    means = np.ascontiguousarray(means, dtype=np.float32)
    n, k = len(means), len(centers)
    dists = np.zeros((n, k), dtype=np.float32)
    for j in range(k):
        dh = np.minimum(
            np.abs(means[:, 0] - centers[j, 0]),
            180.0 - np.abs(means[:, 0] - centers[j, 0]),
        )
        ds = np.abs(means[:, 1] - centers[j, 1])
        dv = np.abs(means[:, 2] - centers[j, 2])
        dists[:, j] = 2.0 * dh + ds + 0.8 * dv
    return np.argmin(dists, axis=1).astype(np.int32)


def _ideal_continuation_idx(
    ab_idx: int,
    n_autotile: int,
    tileset_cols: int,
    tileset_rows: int,
    n_tileset_tiles: int,
) -> int:
    """Candidate index for the tile directly below ab_idx in the tileset sheet, or -1."""
    if ab_idx < n_autotile:
        return -1
    la = ab_idx - n_autotile
    if la < 0 or la >= n_tileset_tiles:
        return -1
    ra, ca = divmod(la, tileset_cols)
    if ra + 1 >= tileset_rows:
        return -1
    ideal_local = (ra + 1) * tileset_cols + ca
    if ideal_local >= n_tileset_tiles:
        return -1
    return n_autotile + ideal_local


def _tile_edge_energy(tile_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 160)
    return float(edges.mean())


def _tile_vertical_stripiness(tile_bgr: np.ndarray) -> float:
    """High when vertical edges dominate (corrugated roof / siding); lower for organic foliage blobs."""
    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    ax = float(np.abs(gx).mean())
    ay = float(np.abs(gy).mean())
    if ax + ay < 1e-6:
        return 0.5
    return ax / (ax + ay)


def _sheet_vertical_bonus(
    shortlist: np.ndarray,
    ab_idx: int,
    n_autotile: int,
    tileset_cols: int,
    tileset_rows: int,
    n_tileset_tiles: int,
) -> np.ndarray:
    """Lower refined score (better) when candidate is the tile directly below the previous pick in the sheet."""
    n = len(shortlist)
    bonus = np.zeros(n, dtype=np.float32)
    if tileset_cols < 1 or tileset_rows < 1 or n_tileset_tiles < 1:
        return bonus
    if ab_idx < n_autotile:
        return bonus
    la = ab_idx - n_autotile
    if la < 0 or la >= n_tileset_tiles:
        return bonus
    ra, ca = divmod(la, tileset_cols)
    if ra + 1 >= tileset_rows:
        return bonus
    ideal = (ra + 1) * tileset_cols + ca
    for k in range(n):
        s = int(shortlist[k])
        if s < n_autotile:
            continue
        ls = s - n_autotile
        if ls < 0 or ls >= n_tileset_tiles:
            continue
        rs, cs = divmod(ls, tileset_cols)
        if ls == ideal:
            bonus[k] = _SHEET_BONUS_EXACT
        elif rs == ra + 1 and abs(cs - ca) == 1:
            bonus[k] = _SHEET_BONUS_ADJ_COL
    return bonus


def _tile_horizontal_slat_score(tile_bgr: np.ndarray) -> float:
    """Corrugated / horizontal-board roofs: row-wise variance pattern."""
    gray = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    row_std = gray.std(axis=1)
    return float(np.clip(row_std.mean() / 42.0, 0.0, 1.0))


def _green_dominance(tile_bgr: np.ndarray) -> float:
    b, g, r = cv2.split(tile_bgr.astype(np.float32))
    mask = (g > r + 10.0) & (g > b + 10.0)
    return float(mask.mean())


def _roof_likeness_tile(tile_bgr: np.ndarray, stripiness: float) -> float:
    """Higher for green corrugated roof boards; lower for lumpy tree canopy."""
    slat = _tile_horizontal_slat_score(tile_bgr)
    gd = _green_dominance(tile_bgr)
    v = 0.38 * stripiness + 0.34 * slat + 0.28 * gd
    return float(np.clip(v, 0.0, 1.0))


def _metadata_tree_to_roof_penalty(
    shortlist: np.ndarray,
    xp_tile_ids: np.ndarray,
    ab_idx: int,
    tag_map: dict[int, frozenset[str]],
) -> np.ndarray:
    """Penalty (add to refined cost) when metadata marks tree/foliage above and roof-like below."""
    n = len(shortlist)
    pen = np.zeros(n, dtype=np.float32)
    if not tag_map:
        return pen
    aid = int(xp_tile_ids[ab_idx])
    atags = tag_map.get(aid, frozenset())
    if not (atags & TAG_TREE_LIKE):
        return pen
    for k in range(n):
        tid = int(xp_tile_ids[int(shortlist[k])])
        ttags = tag_map.get(tid, frozenset())
        if ttags & TAG_ROOF_LIKE:
            pen[k] = _META_TREE_TO_ROOF_PENALTY
    return pen


def _render_preview(
    width: int,
    height: int,
    layer_1: list[int],
    layer_2: list[int],
    layer_3: list[int],
    id_to_idx: dict[int, int],
    candidate_rgb: np.ndarray,
    candidate_alpha: np.ndarray,
) -> np.ndarray:
    canvas = np.zeros((height * TILE_SIZE, width * TILE_SIZE, 3), dtype=np.uint8)
    layers = [layer_1, layer_2, layer_3]
    for layer in layers:
        for idx, tile_id in enumerate(layer):
            if tile_id == 0:
                continue
            candidate_idx = id_to_idx.get(tile_id)
            if candidate_idx is None:
                continue
            y = idx // width
            x = idx % width
            tile = candidate_rgb[candidate_idx]
            alpha = candidate_alpha[candidate_idx].astype(np.float32) / 255.0
            yy = y * TILE_SIZE
            xx = x * TILE_SIZE
            dst = canvas[yy : yy + TILE_SIZE, xx : xx + TILE_SIZE]
            blended = (tile.astype(np.float32) * alpha[..., None] + dst.astype(np.float32) * (1.0 - alpha[..., None])).astype(np.uint8)
            canvas[yy : yy + TILE_SIZE, xx : xx + TILE_SIZE] = blended
    return canvas


def _merge_autotile_and_tileset_candidates(
    autotile_rgb: np.ndarray,
    autotile_alpha: np.ndarray,
    autotile_ids: np.ndarray,
    tileset_rgb: np.ndarray,
    tileset_alpha: np.ndarray,
    tileset_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.concatenate([autotile_rgb, tileset_rgb], axis=0),
        np.concatenate([autotile_alpha, tileset_alpha], axis=0),
        np.concatenate([autotile_ids, tileset_ids], axis=0),
    )


def _resolve_autotile_basenames(
    autotiles_dir: str,
    tilesets_rxdata_path: str,
    tileset_id_for_autotiles: int,
    autotile_basenames: list[str] | None,
) -> list[str]:
    if autotile_basenames:
        names = list(autotile_basenames)
    elif tilesets_rxdata_path:
        names = read_autotile_basenames(tilesets_rxdata_path, tileset_id_for_autotiles)
    else:
        names = discover_autotile_basenames_from_dir(autotiles_dir)
    if len(names) > MAX_AUTOTILE_SLOTS:
        names = names[:MAX_AUTOTILE_SLOTS]
    return names


def analyze_map(
    screenshot_path: str,
    tileset_path: str,
    output_dir: str,
    top_k: int = 5,
    *,
    autotiles_dir: str = "",
    tilesets_rxdata_path: str = "",
    tileset_id_for_autotiles: int = 1,
    autotile_basenames: list[str] | None = None,
    autotile_frame_index: int = 0,
    screenshot_tile_px: int | None = None,
    grid_offset_x: int | None = None,
    grid_offset_y: int | None = None,
    map_width_tiles: int | None = None,
    map_height_tiles: int | None = None,
    tileset_metadata_path: str = "",
    use_clip: bool = False,
    terrain_priors_path: str = "",
) -> AnalyzerOutput:
    logger.info("analyze_map: loading images …")
    logger.info("  screenshot : %s", screenshot_path)
    logger.info("  tileset    : %s", tileset_path)

    screenshot = cv2.imread(screenshot_path, cv2.IMREAD_COLOR)
    tileset = cv2.imread(tileset_path, cv2.IMREAD_UNCHANGED)
    if screenshot is None:
        raise ValueError(f"Could not load screenshot: {screenshot_path}")
    if tileset is None:
        raise ValueError(f"Could not load tileset: {tileset_path}")

    logger.info(
        "  screenshot shape=%s  tileset shape=%s",
        screenshot.shape, tileset.shape,
    )

    logger.info("analyze_map: loading metadata tags …")
    tag_map = load_tileset_tag_map(tileset_path, tileset_metadata_path)
    logger.info("  tag_map entries: %d", len(tag_map))

    terrain_prior = None
    if terrain_priors_path.strip():
        terrain_prior = load_priors(terrain_priors_path.strip())
        if terrain_prior:
            logger.info("Loaded terrain priors from %s", terrain_priors_path)
    if terrain_prior is None:
        terrain_prior = load_priors_for_tileset(tileset_path)
        if terrain_prior:
            logger.info(
                "Loaded terrain priors from cache %s",
                priors_cache_path(tileset_path),
            )

    logger.info("analyze_map: computing grid …")
    if screenshot_tile_px is not None:
        spx = int(screenshot_tile_px)
        gox = 0 if grid_offset_x is None else int(grid_offset_x)
        goy = 0 if grid_offset_y is None else int(grid_offset_y)
        grid_ox = (gox % spx + spx) % spx
        grid_oy = (goy % spx + spx) % spx
    else:
        spx, grid_ox, grid_oy, _ = infer_screenshot_tile_grid_from_bgr(screenshot)

    try:
        raw_cells, tile_cols, tile_rows = extract_cells_bgr(screenshot, spx, grid_ox, grid_oy)
    except ValueError as exc:
        if screenshot_tile_px is not None:
            raise ValueError(
                "Manual grid does not fit this image. Adjust tile size (px) and offsets, "
                "or clear manual grid to use auto-detection."
            ) from exc
        spx, grid_ox, grid_oy = TILE_SIZE, 0, 0
        raw_cells, tile_cols, tile_rows = extract_cells_bgr(screenshot, spx, grid_ox, grid_oy)

    if tile_cols < 4 or tile_rows < 4:
        spx, grid_ox, grid_oy = TILE_SIZE, 0, 0
        raw_cells, tile_cols, tile_rows = extract_cells_bgr(screenshot, spx, grid_ox, grid_oy)

    want_w = map_width_tiles
    want_h = map_height_tiles
    if (want_w is None) ^ (want_h is None):
        raise ValueError("Set both map_width_tiles and map_height_tiles, or neither.")
    if want_w is not None and want_h is not None:
        ww, hh = int(want_w), int(want_h)
        if tile_cols < ww or tile_rows < hh:
            raise ValueError(
                f"Screenshot grid has {tile_cols}×{tile_rows} full tiles; "
                f"cannot crop to requested map size {ww}×{hh}. "
                "Increase tile size, adjust offsets, or lower map dimensions."
            )
        g = raw_cells.reshape(tile_rows, tile_cols, spx, spx, 3)
        raw_cells = g[:hh, :ww].reshape(-1, spx, spx, 3)
        tile_cols, tile_rows = ww, hh

    logger.info(
        "analyze_map: grid resolved — tile_px=%d  offset=(%d,%d)  grid=%dx%d",
        spx, grid_ox, grid_oy, tile_cols, tile_rows,
    )

    flattened_cells = resize_cells_to_match(raw_cells, TILE_SIZE)
    logger.info("analyze_map: extracted %d cells", len(flattened_cells))

    logger.info("analyze_map: slicing tileset candidates …")
    tile_rgb, tile_alpha, tile_xp_ids = _tileset_candidates(tileset, tile_size=TILE_SIZE)
    if len(tile_rgb) == 0:
        raise ValueError("No candidate tiles were extracted from the tileset.")

    ts_cropped = _crop_to_grid(tileset, tile_size=TILE_SIZE)
    gh_ts, gw_ts = ts_cropped.shape[0], ts_cropped.shape[1]
    tileset_cols = max(1, gw_ts // TILE_SIZE)
    tileset_rows = max(1, gh_ts // TILE_SIZE)
    n_tileset_tiles = len(tile_rgb)
    logger.info(
        "  tileset %dx%d tiles  (%d cols × %d rows)",
        n_tileset_tiles, 1, tileset_cols, tileset_rows,
    )

    n_autotile = 0
    if autotiles_dir.strip():
        logger.info("analyze_map: loading autotiles from %s …", autotiles_dir.strip())
        names = _resolve_autotile_basenames(
            autotiles_dir.strip(),
            tilesets_rxdata_path.strip(),
            tileset_id_for_autotiles,
            autotile_basenames,
        )
        at_rgb, at_alpha, at_ids = build_autotile_candidates(
            autotiles_dir.strip(),
            names,
            frame_index=autotile_frame_index,
        )
        n_autotile = len(at_rgb)
        logger.info("  autotile candidates: %d", n_autotile)
        candidate_rgb, candidate_alpha, xp_tile_ids = _merge_autotile_and_tileset_candidates(
            at_rgb, at_alpha, at_ids, tile_rgb, tile_alpha, tile_xp_ids
        )
    else:
        candidate_rgb, candidate_alpha, xp_tile_ids = tile_rgb, tile_alpha, tile_xp_ids

    logger.info("analyze_map: total candidates = %d", len(candidate_rgb))

    logger.info("analyze_map: precomputing Lab, features, edge, stripiness …")
    candidates_lab = _bgr_tiles_to_lab(candidate_rgb)
    candidate_features = _build_feature_matrix(candidate_rgb)
    alpha_fill = (candidate_alpha > 0).mean(axis=(1, 2)).astype(np.float32)
    edge_energy = np.array([_tile_edge_energy(tile) for tile in candidate_rgb], dtype=np.float32)
    stripiness = np.array(
        [_tile_vertical_stripiness(candidate_rgb[i]) for i in range(len(candidate_rgb))],
        dtype=np.float32,
    )
    roof_likeness = np.array(
        [_roof_likeness_tile(candidate_rgb[i], stripiness[i]) for i in range(len(candidate_rgb))],
        dtype=np.float32,
    )
    logger.info("analyze_map: precomputing gradient histograms …")
    grad_hists = _precompute_grad_hists(candidate_rgb)
    logger.info("analyze_map: precomputing edge maps …")
    candidate_edges = _precompute_candidate_edges(candidate_rgb)
    logger.info("analyze_map: precomputing LBP texture histograms …")
    candidate_lbp = _precompute_lbp_hists(candidate_rgb)
    logger.info("analyze_map: precomputing HSV means …")
    candidate_hsv_means = _precompute_candidate_hsv_means(candidate_rgb)
    logger.info("analyze_map: clustering screenshot cells (k=%d) …", _REGION_CLUSTER_K)
    cell_labels, cluster_centers, cell_hsv_means = _cluster_screenshot_cells(
        flattened_cells, k=_REGION_CLUSTER_K
    )
    n_k = len(cluster_centers)
    medoid_idx = _cluster_medoid_indices(cell_labels, cluster_centers, cell_hsv_means, n_k)
    logger.info("analyze_map: assigning candidate clusters …")
    candidate_cluster_labels = _assign_candidate_clusters(candidate_rgb, cluster_centers)
    logger.info("analyze_map: precomputation done.")

    # Optional CLIP text-guided semantic category gate ———————————————————————
    # Assigns every candidate tile to one of N_CATEGORIES semantic labels via
    # cosine similarity with text prompt embeddings. At match time, candidates
    # in the wrong semantic category receive a penalty.  This uses CLIP in its
    # strongest mode (text-image cross-modal) rather than pixel-art image-to-
    # image similarity which performs poorly for sprite data.
    tile_semantic_labels: np.ndarray | None = None
    cell_semantic_labels: np.ndarray | None = None
    if use_clip:
        logger.info(
            "CLIP text-guided mode: assigning semantic categories to %d tiles …",
            len(candidate_rgb),
        )
        tile_semantic_labels = load_or_compute_tile_semantic_labels(
            tileset_path, candidate_rgb
        )
        # Medoid cell per cluster (closest HSV to k-means center), not first in scan order.
        cluster_rep_cells: list[np.ndarray] = []
        for k in range(n_k):
            mi = medoid_idx[k]
            cluster_rep_cells.append(flattened_cells[mi])
        cluster_cat = classify_cluster_centers(cluster_rep_cells)  # (k,)
        # Expand to per-cell labels.
        cell_semantic_labels = cluster_cat[cell_labels]  # (n_cells,)
        logger.info(
            "CLIP: cluster semantic categories: %s",
            [str(c) for c in cluster_cat.tolist()],
        )
    xp_id_to_candidate_idx = {int(tile_id): idx for idx, tile_id in enumerate(xp_tile_ids)}

    layer_1: list[int] = []
    layer_2: list[int] = []
    layer_3: list[int] = []
    confidence: list[float] = []

    refine_k = min(_REFINE_K, len(candidate_rgb))
    n_cells = int(tile_rows * tile_cols)
    cell_best_idx = np.zeros(n_cells, dtype=np.int32)

    for pass_id in range(_MATCH_PASSES):
        frozen = cell_best_idx.copy() if pass_id > 0 else None
        for i, cell in enumerate(flattened_cells):
            row = i // tile_cols
            col = i % tile_cols
            src = frozen if frozen is not None else cell_best_idx

            cell_lab = cv2.cvtColor(cell, cv2.COLOR_BGR2LAB)
            cell_features = cell.reshape(-1).astype(np.float32)
            errors = _mae_numba(candidate_features, cell_features)
            shortlist = _shortlist_indices(errors, refine_k)

            # ── Vertical continuation: resolve above-tile early so we can force-include
            #    the ideal next-row tile in the shortlist BEFORE computing structural scores.
            ab_idx = -1
            ideal_c = -1
            screen_coherence = 9999.0
            if row > 0:
                prev_i = i - tile_cols
                ab_idx = int(src[prev_i])
                prev_cell = flattened_cells[prev_i]
                screen_coherence = float(
                    np.mean(np.abs(cell.astype(np.float32) - prev_cell.astype(np.float32)))
                )
                ideal_c = _ideal_continuation_idx(
                    ab_idx, n_autotile, tileset_cols, tileset_rows, n_tileset_tiles
                )
                # When the two screenshot rows look like the same object (low MAE between
                # them), guarantee that the next-row tileset tile is always evaluated —
                # even if its raw color MAE is high (compositing artefact).
                if ideal_c >= 0 and screen_coherence < _SHEET_STRONG_COHERENCE_THRESH:
                    if ideal_c not in set(shortlist.tolist()):
                        shortlist = np.append(shortlist, [ideal_c])

            # ── Structural scoring on the (possibly extended) shortlist ────────────
            refined = _refine_scores(cell_lab, candidates_lab, shortlist, errors)

            gh_cell = _gradient_hist_vec(cell)
            refined = refined + _GRAD_HIST_W * np.sum(
                np.abs(grad_hists[shortlist] - gh_cell), axis=1
            )
            refined = refined + _NCC_W * _ncc_shortlist_penalty(cell, candidate_rgb, shortlist)
            cg = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
            cell_e = cv2.Canny(cg, 50, 120).astype(np.float32) * (1.0 / 255.0)
            refined = refined + _EDGE_ALIGN_W * np.mean(
                np.abs(candidate_edges[shortlist] - cell_e), axis=(1, 2)
            )

            # ── HSV color-distance penalty ────────────────────────────────────────
            cell_hsv = cv2.cvtColor(cell, cv2.COLOR_BGR2HSV).astype(np.float32)
            cell_hsv_mean = cell_hsv.reshape(-1, 3).mean(axis=0)
            refined = refined + _HSV_DISTANCE_W * _hsv_distance_batch(
                cell_hsv_mean, candidate_hsv_means, shortlist
            )

            # ── Color-region cluster penalty ─────────────────────────────────────
            cell_cluster = int(cell_labels[i])
            wrong_cluster = (candidate_cluster_labels[shortlist] != cell_cluster).astype(np.float32)
            refined = refined + _REGION_CLUSTER_W * wrong_cluster

            # ── LBP texture descriptor ───────────────────────────────────────────
            lbp_cell = _lbp_hist(cell)
            refined = refined + _LBP_W * np.sum(
                np.abs(candidate_lbp[shortlist] - lbp_cell), axis=1
            )

            # ── CLIP text-guided semantic category gate (optional) ────────────────
            # Penalise candidates whose text-classified semantic category differs
            # from the cell's cluster semantic category.  Cheaper and more reliable
            # than image-to-image CLIP similarity for pixel art.
            if tile_semantic_labels is not None and cell_semantic_labels is not None:
                cell_cat = int(cell_semantic_labels[i])
                wrong_cat = (tile_semantic_labels[shortlist] != cell_cat).astype(np.float32)
                refined = refined + _CLIP_CATEGORY_W * wrong_cat

            # ── Horizontal neighbor coherence (ICM) ──────────────────────────────
            if col > 0:
                li = int(src[i - 1])
                refined = refined + _ICM_NEIGHBOR_W * np.mean(
                    np.abs(
                        candidate_rgb[shortlist].astype(np.float32)
                        - candidate_rgb[li].astype(np.float32)
                    ),
                    axis=(1, 2, 3),
                )
                if terrain_prior is not None:
                    left_xp = int(xp_tile_ids[li])
                    refined = refined - _PRIOR_W_RIGHT * terrain_prior.log_bonus_right(
                        left_xp, xp_tile_ids[shortlist].astype(np.int32)
                    )

            # ── Vertical bonuses / penalties ──────────────────────────────────────
            if row > 0 and ab_idx >= 0:
                w_vert = (
                    _VERTICAL_WEIGHT_STRONG
                    if screen_coherence < _VERTICAL_CONT_STRONG_SCREEN
                    else _VERTICAL_WEIGHT_WEAK
                )
                above_tile = candidate_rgb[ab_idx].astype(np.float32)
                sub = candidate_rgb[shortlist].astype(np.float32)
                continuation = np.mean(np.abs(sub - above_tile), axis=(1, 2, 3))
                refined = refined + w_vert * continuation

                if terrain_prior is not None:
                    above_xp = int(xp_tile_ids[ab_idx])
                    refined = refined - _PRIOR_W_DOWN * terrain_prior.log_bonus_down(
                        above_xp, xp_tile_ids[shortlist].astype(np.int32)
                    )

                # Soft sheet-position bonus (always active when tile is in shortlist).
                sheet_b = _sheet_vertical_bonus(
                    shortlist, ab_idx, n_autotile, tileset_cols, tileset_rows, n_tileset_tiles
                )
                refined = refined - sheet_b

                # Strong forced-continuation bonus when screenshot rows are nearly
                # identical — this makes the next-row tile in the sheet dominate
                # regardless of how different its raw color might look.
                if ideal_c >= 0 and screen_coherence < _SHEET_STRONG_COHERENCE_THRESH:
                    mask = (shortlist == ideal_c).astype(np.float32)
                    refined = refined - mask * _SHEET_BONUS_STRONG_COHERENCE

                if (
                    stripiness[ab_idx] < _FOLIAGE_STRIPY_MAX
                    and screen_coherence < _ROOF_SCREEN_COHERENCE_MAX
                ):
                    rl = roof_likeness[shortlist]
                    refined = refined + _ROOF_UNDER_FOLIAGE_W * np.power(
                        rl, _ROOF_LIKENESS_EXPONENT
                    )
                    roof_strip = np.maximum(
                        stripiness[shortlist] - _ROOF_STRIPY_THRESHOLD, 0.0
                    )
                    refined = refined + (_ROOF_UNDER_FOLIAGE_W * 0.35) * roof_strip

                refined = refined + _metadata_tree_to_roof_penalty(
                    shortlist, xp_tile_ids, ab_idx, tag_map
                )

            r_order = np.argsort(refined)
            best_idx = int(shortlist[r_order[0]])
            cell_best_idx[i] = best_idx

            if pass_id != _MATCH_PASSES - 1:
                continue

            alt_idx = int(shortlist[r_order[1]]) if len(shortlist) > 1 and top_k > 1 else None
            best_tile_id = int(xp_tile_ids[best_idx])
            alt_tile_id = int(xp_tile_ids[alt_idx]) if alt_idx is not None else None

            solved = solve_layers(
                best_tile_id=best_tile_id,
                best_error=float(refined[r_order[0]]),
                alt_tile_id=alt_tile_id,
                alt_error=float(refined[r_order[1]]) if alt_idx is not None else None,
                best_alpha_fill=float(alpha_fill[best_idx]),
                alt_alpha_fill=float(alpha_fill[alt_idx]) if alt_idx is not None else None,
                best_edge=float(edge_energy[best_idx]),
                alt_edge=float(edge_energy[alt_idx]) if alt_idx is not None else None,
            )

            if solved.confidence < 0.28:
                solved.l1 = 0
                solved.l2 = 0
                solved.l3 = 0

            layer_1.append(solved.l1)
            layer_2.append(solved.l2)
            layer_3.append(solved.l3)
            confidence.append(solved.confidence)

    # Small cleanup pass to reduce single-cell noise.
    layer_1 = smooth_layer(layer_1, width=tile_cols, height=tile_rows)
    layer_2 = smooth_layer(layer_2, width=tile_cols, height=tile_rows)
    layer_3 = smooth_layer(layer_3, width=tile_cols, height=tile_rows)

    # Render reconstructed preview from solved layers.
    preview = _render_preview(
        width=tile_cols,
        height=tile_rows,
        layer_1=layer_1,
        layer_2=layer_2,
        layer_3=layer_3,
        id_to_idx=xp_id_to_candidate_idx,
        candidate_rgb=candidate_rgb,
        candidate_alpha=candidate_alpha,
    )
    preview_path = str(Path(output_dir) / "reconstructed_preview.png")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(preview_path, preview)

    return AnalyzerOutput(
        width=tile_cols,
        height=tile_rows,
        layers=[layer_1, layer_2, layer_3],
        confidence=confidence,
        preview_path=preview_path,
        source_tile_px=spx,
        grid_offset_x=grid_ox,
        grid_offset_y=grid_oy,
    )

