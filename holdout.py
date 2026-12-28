"""Frozen margin validation plan. Only two exterior planes select the tiles."""

import numpy as np

from contour import STEP, shared_core
from rescue import COARSE, FINE, SIDE

INTERVALS = {COARSE: ((2686, 3070), (7806, 8190)), FINE: ((7548, 8060), (22140, 22524))}


def locations(source):
    """Choose eight aligned columns from shallow to deep, cycling quadrants."""
    ny, nx = source.shape[1] // SIDE, source.shape[2] // SIDE
    y, x = np.indices((ny, nx))
    quadrant = (y >= ny // 2) * 2 + (x >= nx // 2)
    for turn, (a, b) in enumerate(INTERVALS[source.scan]):
        lo = a // STEP - 1
        hi = (b + STEP - 1) // STEP
        d = shared_core(
            source.preview(False, lo, lo + 1)[0], source.preview(False, hi, hi + 1)[0]
        )
        depth = np.median(d[: ny * 4, : nx * 4].reshape(ny, 4, nx, 4), axis=(1, 3))
        available = np.ones_like(y, bool)
        for j, radius in enumerate((1, 2, 3, 4, 5, 6, 8, 12)):
            candidates = available & (quadrant == ((j + turn) % 4))
            idx = np.argmin(np.where(candidates, abs(depth - radius), np.inf))
            cy, cx = np.unravel_index(idx, y.shape)
            available[cy, cx] = False
            yield (a, b, int(cy), int(cx))


def confirmation(source):
    """Second panel. Six disjoint tiles at two new heights and two long gaps.

    Include one column from each clearance stratum. For long gaps even
    immediate neighbors of the original holdout tiles are excluded.
    """
    used = list(locations(source))
    extra = (
        ((3134, 3262), (7614, 7742))
        if source.scan == COARSE
        else ((10940, 11068), (12604, 12732))
    )
    ny, nx = source.shape[1] // SIDE, source.shape[2] // SIDE
    rng = np.random.default_rng(1667001)
    for a, b in extra + INTERVALS[source.scan]:
        lo = a // STEP - 1
        hi = (b + STEP - 1) // STEP
        core = shared_core(
            source.preview(False, lo, lo + 1)[0], source.preview(False, hi, hi + 1)[0]
        )
        depth = np.median(core[: ny * 4, : nx * 4].reshape(ny, 4, nx, 4), axis=(1, 3))
        valid = np.ones_like(depth, bool)
        for _, _, y, x in used:
            valid[max(0, y - 1) : y + 2, max(0, x - 1) : x + 2] = False
        for low, high in [(0, 1.5), (1.5, 2.5), (2.5, 4), (4, 6), (6, 9), (9, np.inf)]:
            choices = np.argwhere(valid & (depth > low) & (depth <= high))
            if len(choices) == 0:
                raise ValueError("Empty clearance stratum")
            y, x = choices[rng.integers(len(choices))]
            yield (a, b, int(y), int(x))
