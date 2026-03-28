"""
Infer how many screen pixels correspond to one RPG Maker tile in a screenshot.

Two screenshots with the same pixel dimensions can show different tile counts if one
is zoomed or captured at another resolution — pixel width/height alone is not enough.

Strategy (layered):
1) Period + offset search on edge energy and autocorrelation (multi-scale).
2) When a visible grid / tile seams exist, refine pitch and phase by **counting** strong
   vertical and horizontal seam peaks and using their median spacing as the period. That
   ties the model to structure in the image rather than only global heuristics.

Fully per-tile “recognition” (classifying each cell) is future work; seam counting is the
practical step toward “count tiles, don’t assume size”.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

# Editor tiles are 32×32; scaled captures often land near 16px, 24px, 32px, 40px, etc.
_MIN_PERIOD = 8
_MAX_PERIOD = 64
_DOWNSCALE_MAX = 1024


def _nms_peaks_1d(v: np.ndarray, min_dist: int) -> list[int]:
    """Greedy non-max suppression of local maxima above an adaptive threshold."""
    n = len(v)
    if n < min_dist * 3:
        return []
    vm = float(np.mean(v))
    vmax = float(np.max(v))
    thresh = vm + 0.28 * (vmax - vm + 1e-9)
    cand = [
        i
        for i in range(1, n - 1)
        if v[i] >= v[i - 1] and v[i] >= v[i + 1] and float(v[i]) >= thresh
    ]
    cand.sort(key=lambda i: float(v[i]), reverse=True)
    out: list[int] = []
    for i in cand:
        if all(abs(i - j) >= min_dist for j in out):
            out.append(i)
    out.sort()
    return out


def _refine_period_offsets_from_seam_peaks(
    gray: np.ndarray,
    period_hint: int,
) -> tuple[int, int, int] | None:
    """
    If vertical/horizontal seam energy shows evenly spaced peaks (visible grid lines),
    return (period, ox, oy) from median peak spacing and first-peak phase.
    Falls back to None when seams are irregular or absent.
    """
    h, w = gray.shape[:2]
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    kx = min(15, w | 1)
    ky = min(15, h | 1)
    if kx % 2 == 0:
        kx += 1
    if ky % 2 == 0:
        ky += 1
    col_prof = cv2.GaussianBlur(gx.sum(axis=0).astype(np.float64).reshape(1, -1), (1, kx), 0).ravel()
    row_prof = cv2.GaussianBlur(gy.sum(axis=1).astype(np.float64).reshape(-1, 1), (ky, 1), 0).ravel()

    min_d = max(6, min(period_hint // 2, 20))
    px = _nms_peaks_1d(col_prof, min_d)
    py = _nms_peaks_1d(row_prof, min_d)
    if len(px) < 5 or len(py) < 5:
        return None

    spx = np.diff(px).astype(np.float64)
    spy = np.diff(py).astype(np.float64)
    mdx = float(np.median(spx))
    mdy = float(np.median(spy))
    if mdx < _MIN_PERIOD or mdy < _MIN_PERIOD:
        return None
    cvx = float(np.std(spx) / (mdx + 1e-6))
    cvy = float(np.std(spy) / (mdy + 1e-6))
    if cvx > 0.13 or cvy > 0.13:
        return None

    p_new = int(round((mdx + mdy) / 2.0))
    p_new = max(_MIN_PERIOD, min(_MAX_PERIOD, p_new))
    ox_new = int(px[0]) % p_new
    oy_new = int(py[0]) % p_new
    return p_new, ox_new, oy_new


def _downscale_gray(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape[:2]
    m = max(h, w)
    if m <= _DOWNSCALE_MAX:
        return gray
    scale = _DOWNSCALE_MAX / float(m)
    nh, nw = int(h * scale), int(w * scale)
    return cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)


def _column_row_edge_strength(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    col_strength = gx.sum(axis=0).astype(np.float64)
    row_strength = gy.sum(axis=1).astype(np.float64)
    return col_strength, row_strength


def _max_tile_count_offsets(w: int, h: int, period: int) -> tuple[int, int, int, int]:
    """Return (ox, oy, ncols, nrows) that maximizes full tile count at this period."""
    best_n = -1
    best: tuple[int, int, int, int] = (0, 0, 0, 0)
    for ox in range(period):
        for oy in range(period):
            ncols = (w - ox) // period
            nrows = (h - oy) // period
            if ncols < 1 or nrows < 1:
                continue
            n = ncols * nrows
            if n > best_n:
                best_n = n
                best = (ox, oy, ncols, nrows)
    return best


def _best_offset_1d(line_strength: np.ndarray, period: int) -> int:
    """Pick starting offset in [0, period) that sums the strongest grid-aligned seams."""
    n = len(line_strength)
    if n == 0 or period < 1:
        return 0
    p = min(period, n)
    best_o, best_v = 0, -1.0
    for ox in range(p):
        total = float(line_strength[ox:n:period].sum())
        if total > best_v:
            best_v, best_o = total, ox
    return best_o


def _grid_edge_score(
    gray: np.ndarray,
    period: int,
    ox: int,
    oy: int,
    col_strength: np.ndarray,
    row_strength: np.ndarray,
) -> float:
    """Higher when Sobel energy falls on vertical/horizontal lines of this grid."""
    h, w = gray.shape[:2]
    s = 0.0
    n = 0
    for x in range(ox, w, period):
        s += float(col_strength[x])
        n += 1
    for y in range(oy, h, period):
        s += float(row_strength[y])
        n += 1
    return s / max(n, 1)


def _normalized_autocorr_strength(gray: np.ndarray, period: int) -> float:
    """How periodic the horizontal/vertical seam energy is at this lag (0..1-ish)."""
    row_sig = np.abs(np.diff(gray.astype(np.float32), axis=0)).mean(axis=1)
    col_sig = np.abs(np.diff(gray.astype(np.float32), axis=1)).mean(axis=0)

    def peak_at(sig: np.ndarray, p: int) -> float:
        v = sig - np.mean(sig)
        if len(v) < p * 3:
            return 0.0
        ac = np.correlate(v, v, mode="full")
        center = len(ac) // 2
        acp = ac[center:]
        a0 = float(acp[0]) if acp[0] > 1e-9 else 1e-9
        if p >= len(acp):
            return 0.0
        return max(0.0, min(1.5, float(acp[p]) / a0))

    r = peak_at(row_sig, period)
    c = peak_at(col_sig, period)
    return (r + c) / 2.0


def _scale_prior(period: int, w: int, h: int) -> float:
    """
    Multi-peak prior: common screenshot scales (~16px GBA-style, 24/32/40/48px RPG Maker captures).
    Avoids a single Gaussian around ~40px, which previously drowned out ~16px grids.
    """
    sigma = 5.2
    peaks = (16.0, 20.0, 24.0, 28.0, 32.0, 40.0, 48.0)
    return max(
        math.exp(-((period - p) ** 2) / (2.0 * sigma * sigma)) for p in peaks
    )


def _dimension_match_prior(period: int, w: int, h: int) -> float:
    """
    Soft preference for periods that yield a plausible tile count per side (scaled maps can be huge).
    """
    if period < 1:
        return 0.0
    nc = w / float(period)
    nr = h / float(period)

    def tile_side_ok(n: float) -> float:
        if n < 4.0:
            return 0.12 + 0.88 * (n / 4.0)
        if n > 220.0:
            return max(0.12, 1.0 - (n - 220.0) / 600.0)
        return 1.0

    return (tile_side_ok(nc) * tile_side_ok(nr)) ** 0.5


def _infer_on_gray(gray: np.ndarray) -> tuple[int, int, int, float]:
    h, w = gray.shape[:2]
    if h < _MIN_PERIOD * 2 or w < _MIN_PERIOD * 2:
        return 32, 0, 0, 0.0

    col_s, row_s = _column_row_edge_strength(gray)
    norm = float((w * h) ** 0.25)

    best_period, best_ox, best_oy = 32, 0, 0
    best_adj = -1.0
    best_raw = 0.0

    for period in range(_MIN_PERIOD, _MAX_PERIOD + 1):
        ox = _best_offset_1d(col_s, period)
        oy = _best_offset_1d(row_s, period)
        raw = _grid_edge_score(gray, period, ox, oy, col_s, row_s)
        ac_strength = _normalized_autocorr_strength(gray, period)
        combined = 0.52 * (raw / norm) + 0.48 * ac_strength
        adj = combined * _scale_prior(period, w, h) * _dimension_match_prior(period, w, h)
        if adj > best_adj:
            best_adj = adj
            best_period, best_ox, best_oy = period, ox, oy
            best_raw = raw

    for delta in (-2, -1, 1, 2):
        p2 = best_period + delta
        if p2 < _MIN_PERIOD or p2 > _MAX_PERIOD:
            continue
        ox2 = _best_offset_1d(col_s, p2)
        oy2 = _best_offset_1d(row_s, p2)
        raw = _grid_edge_score(gray, p2, ox2, oy2, col_s, row_s)
        ac_strength = _normalized_autocorr_strength(gray, p2)
        combined = 0.52 * (raw / norm) + 0.48 * ac_strength
        adj = combined * _scale_prior(p2, w, h) * _dimension_match_prior(p2, w, h)
        if adj > best_adj:
            best_adj = adj
            best_period, best_ox, best_oy = p2, ox2, oy2
            best_raw = raw

    # If the winning period is a harmonic (e.g. 32 vs 16, 48 vs 24), prefer the smaller period when scores are close.
    half = best_period // 2
    if half >= _MIN_PERIOD and best_period % 2 == 0 and best_period >= 32:
        ox_h = _best_offset_1d(col_s, half)
        oy_h = _best_offset_1d(row_s, half)
        raw_h = _grid_edge_score(gray, half, ox_h, oy_h, col_s, row_s)
        ac_h = _normalized_autocorr_strength(gray, half)
        combined_h = 0.52 * (raw_h / norm) + 0.48 * ac_h
        adj_h = combined_h * _scale_prior(half, w, h) * _dimension_match_prior(half, w, h)
        threshold = 0.92 if best_period >= 40 else 0.88
        if adj_h >= best_adj * threshold:
            best_period, best_ox, best_oy = half, ox_h, oy_h
            best_raw = raw_h

    # Prefer grid offsets that maximize full tile count when edge scores are nearly tied
    # (edge-only offsets can shave off rows/columns vs a visually valid grid).
    ox_m, oy_m, nc_m, nr_m = _max_tile_count_offsets(w, h, best_period)
    nc_e = (w - best_ox) // best_period
    nr_e = (h - best_oy) // best_period
    if nc_m * nr_m > nc_e * nr_e:
        raw_m = _grid_edge_score(gray, best_period, ox_m, oy_m, col_s, row_s)
        raw_e = _grid_edge_score(gray, best_period, best_ox, best_oy, col_s, row_s)
        # Grid overlays often peak a seam that is not the crop that yields the most full tiles;
        # accept max-area alignment when edge energy is still strong (typ. ≥65% of peak).
        if raw_m >= raw_e * 0.65:
            best_ox, best_oy = ox_m, oy_m
            best_raw = raw_m

    return best_period, best_ox, best_oy, float(best_raw)


def infer_screenshot_tile_grid_from_bgr(bgr: np.ndarray) -> tuple[int, int, int, float]:
    """
    Returns (tile_px, offset_x, offset_y, score) for aligning the screenshot to a square grid.

    Inference runs on a downscaled copy for speed; offsets and period are mapped back to
    full-resolution pixel coordinates.
    """
    gray_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hf, wf = gray_full.shape[:2]
    gray_small = _downscale_gray(gray_full)
    hi, wi = gray_small.shape[:2]

    period, ox, oy, score = _infer_on_gray(gray_small)

    if hi == hf and wi == wf:
        return period, ox, oy, score

    sx = wf / float(wi)
    sy = hf / float(hi)
    period_full = int(round(period * (sx + sy) / 2.0))
    period_full = max(_MIN_PERIOD, min(_MAX_PERIOD, period_full))
    ox_full = int(round(ox * sx)) % period_full
    oy_full = int(round(oy * sy)) % period_full
    return period_full, ox_full, oy_full, score


def extract_cells_bgr(
    bgr: np.ndarray,
    tile_px: int,
    ox: int,
    oy: int,
) -> tuple[np.ndarray, int, int]:
    """
    Crop to a tile-aligned grid and return cells shaped (n, tile_px, tile_px, 3) in row-major order.
    Also returns column count and row count.
    """
    h, w = bgr.shape[:2]
    tile_px = int(tile_px)
    ox = int(ox) % tile_px if tile_px > 0 else 0
    oy = int(oy) % tile_px if tile_px > 0 else 0
    crop = bgr[oy:h, ox:w]
    ch, cw = crop.shape[:2]
    if tile_px < 1 or ch < tile_px or cw < tile_px:
        raise ValueError("Screenshot is too small for the inferred tile size.")
    ncols = cw // tile_px
    nrows = ch // tile_px
    crop = crop[: nrows * tile_px, : ncols * tile_px]
    # (nrows, tile_px, ncols, tile_px, 3) -> (nrows*ncols, tile_px, tile_px, 3)
    g = crop.reshape(nrows, tile_px, ncols, tile_px, 3)
    g = g.swapaxes(1, 2)
    cells = g.reshape(-1, tile_px, tile_px, 3)
    return cells, ncols, nrows


def resize_cells_to_match(cells: np.ndarray, match_px: int) -> np.ndarray:
    """Resize each cell to match_px × match_px for comparison against the tileset (32×32 in XP)."""
    n = len(cells)
    if n == 0:
        return cells
    _, th, tw, _ = cells.shape
    if th == match_px and tw == match_px:
        return cells
    out = np.empty((n, match_px, match_px, 3), dtype=np.uint8)
    interp = cv2.INTER_AREA if max(th, tw) > match_px else cv2.INTER_LINEAR
    for i in range(n):
        out[i] = cv2.resize(cells[i], (match_px, match_px), interpolation=interp)
    return out
