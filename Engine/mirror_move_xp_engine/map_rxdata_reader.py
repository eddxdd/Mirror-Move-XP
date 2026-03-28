"""Load RPG Maker XP Map*.rxdata files via rubymarshal + RGSS Table parsing."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

from rubymarshal.classes import UserDef, UsrMarshal


def parse_rgss_table(payload: bytes) -> tuple[int, int, int, list[int]]:
    """Decode RGSS Table userdata: dim, xsize, ysize, zsize, int16 values."""
    if len(payload) < 20:
        raise ValueError("Table payload too short")
    dim, xs, ys, zs, count = struct.unpack_from("<5I", payload, 0)
    need = 20 + count * 2
    if len(payload) < need:
        raise ValueError(f"Table size mismatch: need {need} bytes, got {len(payload)}")
    values = list(struct.unpack_from("<" + "h" * count, payload, 20))
    return int(xs), int(ys), int(zs), values


def _table_to_layers(width: int, height: int, zsize: int, values: list[int]) -> tuple[list[int], list[int], list[int]]:
    """RGSS order: x + y*width + z*width*height."""
    size = width * height
    l1 = [0] * size
    l2 = [0] * size
    l3 = [0] * size
    for z in range(min(zsize, 3)):
        layer = (l1, l2, l3)[z]
        for y in range(height):
            for x in range(width):
                idx_flat = y * width + x
                dst = x + y * width + z * size
                if dst < len(values):
                    layer[idx_flat] = int(values[dst])
    return l1, l2, l3


def top_visible_tile_id(l1: list[int], l2: list[int], l3: list[int], i: int) -> int:
    """Topmost non-zero tile id (what the player sees)."""
    t3 = l3[i] if i < len(l3) else 0
    if t3:
        return t3
    t2 = l2[i] if i < len(l2) else 0
    if t2:
        return t2
    return l1[i] if i < len(l1) else 0


def load_map_layers(path: str | Path) -> tuple[int, int, int, list[int], list[int], list[int]]:
    """Load Map.rxdata: returns width, height, tileset_id, layer1, layer2, layer3."""
    from rubymarshal.reader import load

    p = Path(path)
    with p.open("rb") as fh:
        obj = load(fh)

    attrs = obj.attributes if hasattr(obj, "attributes") else {}
    tileset_id = int(attrs.get("@tileset_id", 0))
    width = int(attrs.get("@width", 0))
    height = int(attrs.get("@height", 0))
    raw_data = attrs.get("@data")
    payload: bytes | None = None
    if isinstance(raw_data, UserDef):
        payload = raw_data._private_data
    elif isinstance(raw_data, UsrMarshal):
        payload = raw_data._private_data
    elif raw_data is not None and hasattr(raw_data, "_private_data"):
        payload = getattr(raw_data, "_private_data", None)

    if not payload:
        raise ValueError(f"No @data Table in map: {path}")

    xs, ys, zs, values = parse_rgss_table(payload)
    if xs != width or ys != height:
        # Some maps may disagree; trust table dimensions
        width, height = xs, ys
    l1, l2, l3 = _table_to_layers(width, height, zs, values)
    return width, height, tileset_id, l1, l2, l3


def load_tileset_names(tilesets_path: str | Path) -> dict[int, str]:
    """Return map tileset_index -> tileset graphic name (e.g. 'Outside')."""
    from rubymarshal.reader import load

    out: dict[int, str] = {}
    with Path(tilesets_path).open("rb") as fh:
        arr = load(fh)
    if not isinstance(arr, list):
        return out
    for i, entry in enumerate(arr):
        if entry is None:
            continue
        try:
            att = entry.attributes if hasattr(entry, "attributes") else {}
            gn = att.get("@tileset_name")
            if gn is None:
                gn = att.get("@name")
            if gn is None:
                continue
            name = str(gn)
            if hasattr(gn, "text"):
                name = str(gn.text)
            out[i] = name
        except Exception:
            continue
    return out


def find_tileset_id_by_graphic_name(tilesets_path: str | Path, graphic_name: str) -> int | None:
    """Match e.g. 'Outside' against @tileset_name / @name in Tilesets.rxdata."""
    names = load_tileset_names(tilesets_path)
    g = graphic_name.lower().strip()
    for idx, nm in names.items():
        raw = (nm or "").lower()
        base = Path(nm).stem.lower() if nm else ""
        if base == g or g in base or g in raw:
            return idx
    return None
