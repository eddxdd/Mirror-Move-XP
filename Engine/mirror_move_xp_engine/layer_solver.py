from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CellSolveResult:
    l1: int
    l2: int
    l3: int
    confidence: float


def solve_layers(
    best_tile_id: int,
    best_error: float,
    alt_tile_id: int | None,
    alt_error: float | None,
    best_alpha_fill: float,
    alt_alpha_fill: float | None,
    best_edge: float,
    alt_edge: float | None,
) -> CellSolveResult:
    # Convert match error to a simple 0..1 confidence score.
    confidence = max(0.0, 1.0 - (best_error / 255.0))

    # Ground/base tile goes to L1.
    l1 = best_tile_id
    l2 = 0
    l3 = 0

    # If the best match is a thin/transparent sprite but the runner-up is solid ground,
    # the map cell is usually ground + prop; prefer solid underlay on L1.
    if (
        alt_tile_id is not None
        and alt_error is not None
        and alt_alpha_fill is not None
        and best_alpha_fill < 0.90
        and alt_alpha_fill > best_alpha_fill + 0.04
        and alt_error <= best_error * 1.18 + 2.0
    ):
        l1 = alt_tile_id
        l2 = best_tile_id
        confidence *= 0.88

    # Simple XP layering heuristic:
    # - Mostly opaque, low-edge tiles are likely ground/base -> prefer L1 only.
    # - More detailed tiles with visible transparency can be object tops -> allow L2.
    if (
        l2 == 0
        and alt_tile_id is not None
        and alt_error is not None
        and alt_alpha_fill is not None
        and alt_edge is not None
        and abs(alt_error - best_error) < 10.0
    ):
        alt_looks_overlay = alt_alpha_fill < 0.98 or alt_edge > best_edge * 1.2
        best_looks_ground = best_alpha_fill > 0.97 and best_edge < 30.0
        if alt_looks_overlay and best_looks_ground:
            l2 = alt_tile_id
            confidence *= 0.9

    return CellSolveResult(l1=l1, l2=l2, l3=l3, confidence=confidence)


def smooth_layer(layer_data: list[int], width: int, height: int, passes: int = 3) -> list[int]:
    """Majority-vote smoothing over an 8-neighbour window, run for `passes` iterations.

    A cell is replaced when its tile ID appears strictly fewer times than the
    most-common neighbour ID among the 8 surrounding cells.  Running multiple
    passes propagates corrections outward so small wrong-tile clusters are
    absorbed rather than just single isolated pixels.
    """
    grid = np.array(layer_data, dtype=np.int32).reshape(height, width)

    for _ in range(passes):
        out = grid.copy()
        for y in range(1, height - 1):
            for x in range(1, width - 1):
                center = grid[y, x]
                # Collect all 8 neighbours (skip zeros — empty cells shouldn't vote).
                neighbors = []
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        v = int(grid[y + dy, x + dx])
                        if v != 0:
                            neighbors.append(v)
                if not neighbors:
                    continue
                majority = max(set(neighbors), key=neighbors.count)
                majority_count = neighbors.count(majority)
                center_count = neighbors.count(center)
                # Replace only when the majority tile clearly dominates and the
                # current tile is a minority (outvoted by at least 2 votes).
                if majority != center and majority_count >= center_count + 2:
                    out[y, x] = majority
        grid = out

    return grid.reshape(-1).tolist()

