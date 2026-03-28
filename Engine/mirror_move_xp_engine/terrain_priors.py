"""Statistics learned from existing maps (same tileset) to bias the matcher.

Collects:
  * Directional adjacency: P(tile_right | tile_left), P(tile_below | tile_above)
    from all 4-neighbour pairs on *top-visible* tile per cell.
  * Optional cross-map edge pairs from ``map_edges.json`` (aligned borders between
    connected maps — map continuations).

Saved as JSON next to the cache hash for the tileset image path used at analysis time.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .map_rxdata_reader import top_visible_tile_id

logger = logging.getLogger(__name__)

_PRIOR_CACHE_ROOT = Path.home() / ".mirror_move_xp" / "priors"

# Weight applied in analyzer: subtract prior_bonus * this (higher = trust data more).
DEFAULT_PRIOR_WEIGHT = 3.2


@dataclass
class TerrainPriorModel:
    """Sparse counts converted to smoothed log-probability bonuses."""

    tileset_graphic: str
    source_maps: list[int] = field(default_factory=list)
    # (a, b) -> count for "b is to the right of a"
    right_counts: dict[str, int] = field(default_factory=dict)
    down_counts: dict[str, int] = field(default_factory=dict)
    # row_sum[a] = total times a appeared as left / top context
    right_from_sum: dict[int, int] = field(default_factory=dict)
    down_from_sum: dict[int, int] = field(default_factory=dict)
    tile_freq: dict[int, int] = field(default_factory=dict)

    def _key(self, a: int, b: int) -> str:
        return f"{a},{b}"

    def log_bonus_right(self, left_id: int, cand_ids: np.ndarray) -> np.ndarray:
        """Log-bonus shape (k,) for candidates when left neighbour is left_id."""
        return self._log_bonus(left_id, cand_ids, self.right_counts, self.right_from_sum)

    def log_bonus_down(self, above_id: int, cand_ids: np.ndarray) -> np.ndarray:
        return self._log_bonus(above_id, cand_ids, self.down_counts, self.down_from_sum)

    def _log_bonus(
        self,
        ctx_id: int,
        cand_ids: np.ndarray,
        counts: dict[str, int],
        from_sum: dict[int, int],
    ) -> np.ndarray:
        if ctx_id <= 0:
            return np.zeros(len(cand_ids), dtype=np.float32)
        denom = float(from_sum.get(ctx_id, 0))
        vocab = max(len(self.tile_freq), 1)
        alpha = 0.15  # Laplace smoothing
        out = np.zeros(len(cand_ids), dtype=np.float32)
        denom_s = denom + alpha * vocab
        for i in range(len(cand_ids)):
            b = int(cand_ids[i])
            if b <= 0:
                continue
            c = counts.get(self._key(ctx_id, b), 0)
            p = (c + alpha) / denom_s if denom_s > 0 else 1.0 / vocab
            out[i] = math.log(max(p, 1e-12))
        return out


def _count_map_layers(
    width: int,
    height: int,
    l1: list[int],
    l2: list[int],
    l3: list[int],
    right_counts: defaultdict[tuple[int, int], int],
    down_counts: defaultdict[tuple[int, int], int],
    from_right: defaultdict[int, int],
    from_down: defaultdict[int, int],
    tile_freq: defaultdict[int, int],
) -> None:
    size = width * height
    top = [top_visible_tile_id(l1, l2, l3, i) for i in range(size)]
    for i, t in enumerate(top):
        if t > 0:
            tile_freq[t] += 1
    for y in range(height):
        for x in range(width):
            i = y * width + x
            a = top[i]
            if a <= 0:
                continue
            if x + 1 < width:
                b = top[i + 1]
                if b > 0:
                    right_counts[(a, b)] += 1
                    from_right[a] += 1
            if y + 1 < height:
                b = top[i + width]
                if b > 0:
                    down_counts[(a, b)] += 1
                    from_down[a] += 1


def _dict_int_keys(d: dict[tuple[int, int], int]) -> dict[str, int]:
    return {f"{a},{b}": v for (a, b), v in d.items()}


def _int_dict_plain(d: defaultdict[int, int] | dict[int, int]) -> dict[str, int]:
    return {str(k): int(v) for k, v in d.items()}


def build_priors_from_data_dir(
    data_dir: str | Path,
    tilesets_rxdata: str | Path,
    *,
    graphic_name: str = "Outside",
    map_glob: str = "Map*.rxdata",
    edges_json: str | Path | None = None,
) -> TerrainPriorModel:
    """Scan all maps using the tileset whose graphic name matches (e.g. Outside)."""
    from .map_rxdata_reader import find_tileset_id_by_graphic_name, load_map_layers

    data_path = Path(data_dir)
    ts_path = Path(tilesets_rxdata)
    tid = find_tileset_id_by_graphic_name(ts_path, graphic_name)
    if tid is None:
        raise ValueError(
            f"No tileset in {ts_path} matches graphic name {graphic_name!r}. "
            "Check Tilesets.rxdata — @tileset_name should contain that string."
        )
    logger.info("Using tileset_id=%d for graphic %r", tid, graphic_name)

    right_counts: defaultdict[tuple[int, int], int] = defaultdict(int)
    down_counts: defaultdict[tuple[int, int], int] = defaultdict(int)
    from_right: defaultdict[int, int] = defaultdict(int)
    from_down: defaultdict[int, int] = defaultdict(int)
    tile_freq: defaultdict[int, int] = defaultdict(int)
    used_maps: list[int] = []

    for map_path in sorted(data_path.glob(map_glob)):
        try:
            w, h, ts_id, l1, l2, l3 = load_map_layers(map_path)
        except Exception as exc:
            logger.debug("Skip %s: %s", map_path.name, exc)
            continue
        if ts_id != tid:
            continue
        mid = int(map_path.stem.replace("Map", ""))
        used_maps.append(mid)
        _count_map_layers(w, h, l1, l2, l3, right_counts, down_counts, from_right, from_down, tile_freq)

    # Cross-map edges (optional)
    if edges_json and Path(edges_json).is_file():
        _apply_edge_json(
            Path(edges_json),
            data_path,
            tid,
            down_counts,
            from_down,
            used_maps,
        )

    return TerrainPriorModel(
        tileset_graphic=graphic_name,
        source_maps=sorted(set(used_maps)),
        right_counts=_dict_int_keys(right_counts),
        down_counts=_dict_int_keys(down_counts),
        right_from_sum=_int_dict_plain(from_right),
        down_from_sum=_int_dict_plain(from_down),
        tile_freq=_int_dict_plain(tile_freq),
    )


def _apply_edge_json(
    edges_path: Path,
    data_dir: Path,
    expected_tileset_id: int,
    down_counts: defaultdict[tuple[int, int], int],
    from_down: defaultdict[int, int],
    used_maps: list[int],
) -> None:
    """Add (top_row of map_b below, bottom_row of map_a) style pairs.

    JSON format::
        {
          "edges": [
            {"map_a": 3, "map_b": 4, "edge": "map_a_south_to_map_b_north"},
            ...
          ]
        }
    Each entry: map_a's SOUTH edge aligns with map_b's NORTH edge (same width).
    """
    from .map_rxdata_reader import load_map_layers, top_visible_tile_id

    try:
        payload = json.loads(edges_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Could not read edge file %s: %s", edges_path, exc)
        return
    edges = payload.get("edges") if isinstance(payload, dict) else None
    if not edges:
        return

    maps_cache: dict[int, tuple[int, int, list[int], list[int], list[int]]] = {}

    def get_map(mid: int):
        if mid in maps_cache:
            return maps_cache[mid]
        p = data_dir / f"Map{mid:03d}.rxdata"
        if not p.is_file():
            p = data_dir / f"Map{mid}.rxdata"
        if not p.is_file():
            return None
        w, h, ts, l1, l2, l3 = load_map_layers(p)
        if ts != expected_tileset_id:
            return None
        maps_cache[mid] = (w, h, l1, l2, l3)
        return maps_cache[mid]

    for e in edges:
        try:
            ma = int(e["map_a"])
            mb = int(e["map_b"])
        except Exception:
            continue
        edge = str(e.get("edge", "map_a_south_to_map_b_north"))
        da = get_map(ma)
        db = get_map(mb)
        if not da or not db:
            continue
        wa, ha, l1a, l2a, l3a = da
        wb, hb, l1b, l2b, l3b = db
        if edge == "map_a_south_to_map_b_north":
            if wa != wb or ha < 1 or hb < 1:
                continue
            y_a = ha - 1
            y_b = 0
            for x in range(wa):
                ia = y_a * wa + x
                ib = y_b * wb + x
                ta = top_visible_tile_id(l1a, l2a, l3a, ia)
                tb = top_visible_tile_id(l1b, l2b, l3b, ib)
                if ta > 0 and tb > 0:
                    down_counts[(ta, tb)] += 1
                    from_down[ta] += 1
        # extend with east/west if needed later
    logger.info(
        "Applied cross-map edges from %s (maps cache size %d)",
        edges_path,
        len(maps_cache),
    )


def priors_cache_path(tileset_image_path: str | Path) -> Path:
    with open(tileset_image_path, "rb") as fh:
        h = hashlib.md5(fh.read()).hexdigest()[:12]
    _PRIOR_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    return _PRIOR_CACHE_ROOT / f"terrain_{h}.json"


def save_priors(model: TerrainPriorModel, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "tileset_graphic": model.tileset_graphic,
        "source_maps": model.source_maps,
        "right_counts": model.right_counts,
        "down_counts": model.down_counts,
        "right_from_sum": model.right_from_sum,
        "down_from_sum": model.down_from_sum,
        "tile_freq": model.tile_freq,
    }
    p.write_text(json.dumps(data, indent=0), encoding="utf-8")
    logger.info("Wrote terrain priors: %s", p)


def load_priors(path: str | Path) -> TerrainPriorModel | None:
    p = Path(path)
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning("Bad priors file %s: %s", p, exc)
        return None
    def _ik(d: dict) -> dict[int, int]:
        return {int(k): int(v) for k, v in d.items()}

    return TerrainPriorModel(
        tileset_graphic=str(data.get("tileset_graphic", "")),
        source_maps=list(data.get("source_maps", [])),
        right_counts={str(k): int(v) for k, v in data.get("right_counts", {}).items()},
        down_counts={str(k): int(v) for k, v in data.get("down_counts", {}).items()},
        right_from_sum=_ik(data.get("right_from_sum", {})),
        down_from_sum=_ik(data.get("down_from_sum", {})),
        tile_freq=_ik(data.get("tile_freq", {})),
    )


def load_priors_for_tileset(tileset_image_path: str | Path) -> TerrainPriorModel | None:
    return load_priors(priors_cache_path(tileset_image_path))
