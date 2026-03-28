from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

# RPG Maker XP autotiles use tile ids 48..383 (7 slots x 48 patterns).
XP_AUTOTILE_FIRST_ID = 48
XP_AUTOTILE_PATTERNS = 48
XP_AUTOTILE_FRAME_W = 96  # pixels per animation frame (3 * 32)
# RPG Maker XP allows up to this many autotile image slots per tileset.
XP_AUTOTILE_SLOT_COUNT = 7


def _quarter_rects() -> list[tuple[float, float, int, int]]:
    raw_path = Path(__file__).resolve().parent / "data" / "autotile_quarters.json"
    data = json.loads(raw_path.read_text(encoding="utf-8"))
    return [(row[0], row[1], row[2], row[3]) for row in data]


_QUARTERS = _quarter_rects()


def discover_autotile_basenames_from_dir(autotiles_dir: str | Path) -> list[str]:
    """
    When Tilesets.rxdata is not used, take up to XP_AUTOTILE_SLOT_COUNT PNG stems from the
    autotiles folder (sorted by filename, case-insensitive) so analysis works from a folder alone.
    """
    base = Path(autotiles_dir)
    if not base.is_dir():
        raise ValueError(f"autotiles_dir is not a directory: {base}")
    pngs = sorted(
        [p for p in base.iterdir() if p.is_file() and p.suffix.lower() == ".png"],
        key=lambda p: p.name.lower(),
    )
    if not pngs:
        raise ValueError(
            f"No .png files in autotiles_dir ({base}). Add autotile images or set tilesets_rxdata_path."
        )
    return [p.stem for p in pngs[:XP_AUTOTILE_SLOT_COUNT]]


def read_autotile_basenames(tilesets_rxdata_path: str, tileset_id: int) -> list[str]:
    from rubymarshal.reader import load

    path = Path(tilesets_rxdata_path)
    if not path.is_file():
        raise ValueError(f"Tilesets.rxdata not found: {path}")
    with path.open("rb") as handle:
        tilesets = load(handle)
    entry = tilesets[int(tileset_id)]
    names = entry.attributes["@autotile_names"]
    return [str(n) for n in names]


def compose_autotile_tile(
    autotile_img: np.ndarray,
    pattern_index: int,
    frame_index: int = 0,
) -> np.ndarray:
    """
    Build one 32x32 tile for the given pattern (0..47), using mkxp's quarter table.
    `autotile_img` is BGR or BGRA (OpenCV imread).
    """
    if pattern_index < 0 or pattern_index >= XP_AUTOTILE_PATTERNS:
        raise ValueError(f"pattern_index must be 0..{XP_AUTOTILE_PATTERNS - 1}, got {pattern_index}")
    h, w = autotile_img.shape[:2]
    frames = max(1, w // XP_AUTOTILE_FRAME_W)
    if frame_index < 0 or frame_index >= frames:
        frame_index = 0
    x_off = frame_index * XP_AUTOTILE_FRAME_W

    ch = autotile_img.shape[2] if autotile_img.ndim == 3 else 1
    if ch == 1:
        autotile_img = cv2.cvtColor(autotile_img, cv2.COLOR_GRAY2BGR)
        ch = 3
    out = np.zeros((32, 32, autotile_img.shape[2]), dtype=np.uint8)
    base = pattern_index * 4
    dest = [(0, 0), (16, 0), (0, 16), (16, 16)]

    for qi in range(4):
        fx, fy, fw, fh = _QUARTERS[base + qi]
        x0 = int(fx) + x_off
        y0 = int(fy)
        if x0 + fw > w or y0 + fh > h:
            continue
        piece = autotile_img[y0 : y0 + fh, x0 : x0 + fw]
        if piece.size == 0:
            continue
        piece16 = cv2.resize(piece, (16, 16), interpolation=cv2.INTER_NEAREST)
        dy, dx = dest[qi]
        out[dy : dy + 16, dx : dx + 16] = piece16
    return out


def xp_autotile_id(slot_index: int, pattern_index: int) -> int:
    if slot_index < 0:
        raise ValueError("slot_index must be non-negative")
    return XP_AUTOTILE_FIRST_ID + slot_index * XP_AUTOTILE_PATTERNS + pattern_index


def build_autotile_candidates(
    autotiles_dir: str | Path,
    autotile_basenames: list[str],
    frame_index: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load all autotile slots (in order) and return stacked candidates:
    rgb (N,32,32,3), alpha (N,32,32), tile_ids (N,) with RPG Maker XP ids.
    """
    base = Path(autotiles_dir)
    if not base.is_dir():
        raise ValueError(f"autotiles_dir is not a directory: {base}")

    rgb_list: list[np.ndarray] = []
    alpha_list: list[np.ndarray] = []
    ids_list: list[int] = []

    for slot_index, name in enumerate(autotile_basenames):
        stem = Path(str(name).strip()).stem
        png_path = base / f"{stem}.png"
        if not png_path.is_file():
            png_path = base / f"{stem}.PNG"
        if not png_path.is_file():
            raise ValueError(f"Autotile image not found for slot {slot_index} ({name}): {base / (stem + '.png')}")

        img = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Failed to read autotile: {png_path}")

        for pattern in range(XP_AUTOTILE_PATTERNS):
            tile = compose_autotile_tile(img, pattern, frame_index=frame_index)
            if tile.shape[2] == 4:
                bgr = tile[:, :, :3]
                a = tile[:, :, 3]
            else:
                bgr = tile[:, :, :3]
                a = np.full((32, 32), 255, dtype=np.uint8)
            rgb_list.append(bgr)
            alpha_list.append(a.astype(np.uint8))
            ids_list.append(xp_autotile_id(slot_index, pattern))

    if not rgb_list:
        raise ValueError("No autotile patterns were built (empty autotile list?)")

    stacked_rgb = np.stack(rgb_list, axis=0)
    stacked_alpha = np.stack(alpha_list, axis=0)
    stacked_ids = np.array(ids_list, dtype=np.int32)
    return stacked_rgb, stacked_alpha, stacked_ids
