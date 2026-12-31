"""Refine a proposed 3C mask from the motion of its two visible rims."""

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter

from flank import CELL, WIDTH
from rescue import SIDE

HISTORY = 20


def _face(planes):
    """Read from the gap outwards. Each observation covers an 8 × 8 cell."""

    def occupied(data):
        return data.reshape(-1, WIDTH, CELL, WIDTH, CELL).any(axis=(0, 2, 4))

    near = occupied(planes[:CELL])
    outer = occupied(planes[CELL : 2 * CELL])
    past = occupied(planes[2 * CELL :])
    stable = near & outer
    loss = int(outer.sum()) - int(near.sum())
    return stable, loss, past.sum() >= outer.sum()


def _corners(ct):
    """Flag dark troughs where the signal also turns in depth."""
    mean = ct.reshape(WIDTH, CELL, WIDTH, CELL, WIDTH, CELL).mean(axis=(1, 3, 5))
    x = maximum_filter(mean, (1, 1, 3))
    y = maximum_filter(mean, (1, 3, 1))
    low = mean == minimum_filter(mean, (3, 1, 1))
    return low & (np.maximum(x, y) > 2 * mean) & (np.minimum(x, y) > 1.15 * mean)


def carry(left, right, ct, seed):
    """Return a new 16³ support grid from two flanks, CT and an initial mask.

    Flanks are 20 exterior planes each in increasing Z. The original CT is
    a 128³ cube in the masked scan's display window. The seed is Boolean.
    """
    if left.shape != (HISTORY, SIDE, SIDE) or left.shape != right.shape:
        raise ValueError("Expected twenty planes on each side")
    if ct.shape != (SIDE,) * 3 or ct.dtype != np.uint8:
        raise ValueError("Use the windowed 128³ CT slab")
    if seed.shape != (WIDTH,) * 3 or seed.dtype != bool:
        raise ValueError("Expected a Boolean mask on the native 16³ grid")

    front, back = _face(left[::-1]), _face(right)
    out = seed.copy()
    reverse = front[0].sum() < back[0].sum()
    if reverse:
        front, back = back, front
        out, ct = out[::-1], ct[::-1]

    wide, loss, sustained = front
    thin, other_loss, _ = back
    large, small = wide.sum(), thin.sum()
    if not small or small == large:
        return seed.copy()

    # A broad common footprint can carry the nearer face a quarter of
    # the way across the gap, leaving one cell of clearance at the rim.
    broad = small >= 6 * WIDTH and 10 * WIDTH <= large <= 14 * WIDTH
    extra = np.zeros_like(out)
    if broad:
        extra[:4] = minimum_filter(wide, 3)

    # A translating edge loses area on entry and gains it on exit. Require
    # comparable speeds and confirmation from the third, partial slab.
    gain = -other_loss
    matched = min(loss, gain) > 0 and max(loss, gain) <= 2 * min(loss, gain)
    if matched and sustained and 2 * small >= large:
        extra[:6] |= wide & maximum_filter(thin, 9)
    # If both broad ends narrow inward, stop at the midpoint and
    # require support within four cells on the opposite face.
    if broad and min(loss, other_loss) > 0:
        extra[:8] |= wide & maximum_filter(thin, 9)
    out |= extra & ~_corners(ct)
    return out[::-1] if reverse else out
