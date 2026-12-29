"""Extend a fine-scan contour using the native mask on either side of a gap."""

from functools import lru_cache, partial

import numpy as np
from scipy import ndimage

from contour import STEP
from rescue import BANDS, FINE, SIDE

CELL = 8
WIDTH = SIDE // CELL
HISTORY = 6
HALO = (HISTORY + 1) * CELL
LOOKBACK = 8


def preview_ranges(bands, a, b, depth):
    """Stop at the first gap on each side, including the real scan defects."""
    gaps = [(i, j) for scan, i, j in BANDS.values() if scan == FINE] + list(bands)
    left = a // STEP
    right = (b + STEP - 1) // STEP
    first = max(0, left - LOOKBACK)
    last = min(depth // STEP, right + LOOKBACK)
    for i, j in gaps:
        if j <= a:
            first = max(first, (j + STEP - 1) // STEP)
        if i >= b:
            last = min(last, i // STEP)
    return [(first, left), (right, last)]


def _persistent(source, bands, a, b):
    # Compare a longer history to catch temporary changes in mask width.
    ranges = preview_ranges(bands, a, b, source.shape[0])
    stable = np.zeros(tuple((v + STEP - 1) // STEP for v in source.shape[1:]), bool)
    for start, stop in ranges:
        if stop - start >= 3:
            images = source.preview(False, start, stop)
            stable |= (images > 16).mean(axis=0) >= 0.75
    return stable


def _read(source, y, x, start, stop):
    parts = []
    while start < stop:
        tile, offset = divmod(start, SIDE)
        count = min(stop - start, SIDE - offset)
        parts.append(source.tile(False, (tile, y, x))[offset : offset + count])
        start += count
    return np.concatenate(parts)


def _occupied(planes):
    # A nonzero measurement establishes membership of the whole mask cell.
    return planes.reshape(len(planes), WIDTH, CELL, WIDTH, CELL).any(axis=(0, 2, 4))


def _distance(mask):
    # Signed distance from the cell centre to the nearest change of mask.
    limit = WIDTH // 2
    if mask.all() or not mask.any():
        return np.full(mask.shape, limit if mask.all() else -limit)
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    return np.clip(np.where(mask, inside - 0.5, 0.5 - outside), -limit, limit)


def _profile(stack):
    """Read six complete cells from the gap outward, starting with the closest."""
    fields = np.stack(
        [_distance(_occupied(group)) for group in np.split(stack, HISTORY)]
    )
    return np.median(fields, axis=0), fields.std(axis=0), (fields[:2] > 0).all(axis=0)


def predict(source, bands, a, b, y, x, *, history):
    """Return one Boolean plane per 8-slice mask cell, plus its Z origin."""
    # The mask grid starts at the high-Z end. A cut through a cell leaves
    # direct evidence in its visible half, unlike a cut along a grid face.
    height, rows, cols = source.shape
    if (y + 1) * SIDE > rows or (x + 1) * SIDE > cols:
        return None
    lo = a - (a - height) % CELL
    hi = b + (height - b) % CELL
    first, last = lo - HISTORY * CELL, hi + HISTORY * CELL
    if first < 0 or last > height or b - a < CELL:
        return None
    if any((i, j) != (a, b) and i < last and j > first for i, j in bands):
        return None

    left = _read(source, y, x, first, a)
    right = _read(source, y, x, b, last)
    if left.shape[1:] != (SIDE, SIDE) or right.shape[1:] != (SIDE, SIDE):
        return None
    before, spread_l, near_l = _profile(left[: lo - first][::-1])
    after, spread_r, near_r = _profile(right[hi - b :])

    cells = np.empty(((hi - lo) // CELL, WIDTH, WIDTH), dtype=bool)
    head, tail = int(lo < a), int(hi > b)
    if head:
        cells[0] = _occupied(left[lo - first :])
    if tail:
        cells[-1] = _occupied(right[: hi - b])

    interior = cells[head : len(cells) - tail]
    k = np.arange(len(interior))[:, None, None]
    t = (2 * k + 1 + head) / (2 * len(interior) + head + tail)
    # Leave more clearance when both outlines fluctuate or the nearest
    # observation is more than 64 slices away.
    clearance = np.maximum(1.5, 1 + 2 * np.minimum(spread_l, spread_r))
    depth = np.minimum(k, len(interior) - 1 - k)
    margin = clearance + 0.5 * (depth == 0) + np.maximum(0, depth - 7) / 8
    interior[:] = (1 - t) * before + t * after > margin

    # Keep narrow strips that erosion would remove when both adjacent
    # 16-slice blocks support the strip. Stop 64 slices from either end.
    strip = near_l & near_r & (depth < 8)
    if head and tail:
        strip &= np.where(t < 0.5, cells[0], cells[-1])
    interior |= strip
    if head and tail:
        # The two cut cells directly show where the gap starts and ends.
        if cells[0].any() and cells[-1].any():
            interior &= cells[0] | cells[-1]
        else:
            interior[:] = False
    else:
        # Without two anchors, don't bridge a shift larger than half a tile.
        interior &= np.abs(before - after) <= WIDTH // 2

    n = SIDE // STEP
    patch = history(a, b)[y * n : (y + 1) * n, x * n : (x + 1) * n]
    scale = STEP // CELL
    interior &= patch.repeat(scale, 0).repeat(scale, 1)
    return lo, cells


class Review:
    """Cache the coarse history per band and the last few native columns."""

    def __init__(self, source, bands):
        history = lru_cache(maxsize=4)(partial(_persistent, source, bands))
        self.column = lru_cache(maxsize=8)(
            partial(predict, source, bands, history=history)
        )

    def extend(self, evidence, a, b, low, y, x):
        result = self.column(a, b, y, x)
        if result is None:
            return
        origin, cells = result
        z = low + np.arange(len(evidence))
        proposal = cells[(z - origin) // CELL]
        extra = proposal.repeat(CELL, 1).repeat(CELL, 2)
        evidence[extra & (evidence == 0)] = 3
