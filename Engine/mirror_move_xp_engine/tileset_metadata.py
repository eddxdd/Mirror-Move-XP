"""Optional sidecar tags for tileset tiles — does not split the PNG; RPG Maker still uses one image.

Place a JSON file next to the tileset image with the same base name, e.g.::

    Outside.png
    Outside.tags.json

Keys are RPG Maker XP tile ids (384, 385, …). Values are tag strings you choose::

    {
      "402": ["tree", "canopy"],
      "403": ["tree", "trunk"],
      "450": ["roof", "corrugated", "green_roof"]
    }

Tags are matched case-insensitively. Special handling: if the tile above was tagged as
tree/foliage and a candidate is tagged as roof, a large penalty is applied during matching.
You can extend this file over time without changing code.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Groups used by the analyzer (subset of user tags).
TAG_TREE_LIKE = frozenset(
    {"tree", "foliage", "canopy", "trunk", "leaves", "tree_top", "tree_mid", "tree_bottom"}
)
TAG_ROOF_LIKE = frozenset({"roof", "rooftop", "corrugated", "shingle", "green_roof", "roof_green"})
TAG_DOOR_LIKE = frozenset({"door", "doors", "window", "windows"})


def _normalize_tag_set(raw: Any) -> frozenset[str]:
    if isinstance(raw, list):
        return frozenset(str(x).strip().lower() for x in raw if str(x).strip())
    if isinstance(raw, str):
        return frozenset(x.strip().lower() for x in raw.split(",") if x.strip())
    return frozenset()


def _parse_tile_tag_map(data: Any) -> dict[int, frozenset[str]]:
    out: dict[int, frozenset[str]] = {}
    if isinstance(data, dict) and "tiles" in data:
        data = data["tiles"]
    if not isinstance(data, dict):
        return out
    for k, v in data.items():
        try:
            tid = int(k)
        except (TypeError, ValueError):
            continue
        tags = _normalize_tag_set(v)
        if tags:
            out[tid] = tags
    return out


def load_tileset_tag_map(tileset_path: str, explicit_json_path: str = "") -> dict[int, frozenset[str]]:
    """Load first available JSON: explicit path, else ``<stem>.tags.json`` beside the tileset."""
    candidates: list[Path] = []
    if explicit_json_path.strip():
        candidates.append(Path(explicit_json_path.strip()))
    base = Path(tileset_path)
    candidates.append(base.with_name(base.stem + ".tags.json"))

    for p in candidates:
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        return _parse_tile_tag_map(data)
    return {}
