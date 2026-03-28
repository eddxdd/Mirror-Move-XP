from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def _file_hash(path: str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def load_cached_tileset_features(cache_root: str, tileset_path: str) -> np.ndarray | None:
    cache_dir = Path(cache_root)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _file_hash(tileset_path)
    feature_file = cache_dir / f"{key}.json"
    if not feature_file.exists():
        return None
    payload = json.loads(feature_file.read_text(encoding="utf-8"))
    return np.array(payload["features"], dtype=np.float32)


def save_cached_tileset_features(cache_root: str, tileset_path: str, features: np.ndarray) -> None:
    cache_dir = Path(cache_root)
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _file_hash(tileset_path)
    feature_file = cache_dir / f"{key}.json"
    payload = {"features": features.tolist()}
    feature_file.write_text(json.dumps(payload), encoding="utf-8")

