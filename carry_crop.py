"""Export paired ScrollLab and Carry views of the real PHerc1667 3C gap."""

import argparse
import sys
from pathlib import Path

import numpy as np

from carry import CELL, HISTORY, carry
from crop import export
from flank_check import stack
from overlay import Crop, repair_plane_stack
from rescue import BANDS, FINE, SIDE
from source import Remote

_, START, STOP = BANDS["3C"]


def scrolllab(folder):
    """Use the caller's checkout of ScrollLab-PHerc1667 for initial support."""
    folder = folder.resolve(strict=True)
    if not (folder / "boundary_check.py").is_file():
        raise FileNotFoundError("Pass the root of the ScrollLab checkout")
    sys.path.insert(0, str(folder))
    try:
        import boundary_check
    finally:
        sys.path.pop(0)
    if Path(boundary_check.__file__).resolve().parent != folder:
        raise ImportError("Already loaded a different ScrollLab checkout")
    return boundary_check.refine_support


def masks(source, start, y, x, propose):
    """Only pass the observed flanks and corresponding original CT to either rule."""
    if source.scan != FINE or (start - START) % CELL:
        raise ValueError("Expected a cell-aligned window of the 3.24 micron scan")
    stop = start + SIDE
    if start < HISTORY or stop + HISTORY > source.shape[0]:
        raise ValueError("Not enough visible depth")
    if any(i < 0 or (i + 1) * SIDE > n for i, n in zip((y, x), source.shape[1:])):
        raise ValueError("Expected a complete XY tile")
    blank = np.zeros((SIDE + 2 * HISTORY, SIDE, SIDE), dtype="u1")
    left, right = blank[:HISTORY], blank[-HISTORY:]
    left[:] = stack(source, False, start - HISTORY, start, y, x)
    right[:] = stack(source, False, stop, stop + HISTORY, y, x)
    ct = FINE.window(stack(source, True, start, stop, y, x))
    seed = propose(blank, HISTORY, HISTORY + SIDE, ct)
    if seed.shape != ct.shape:
        raise ValueError("Expected a full-resolution seed")
    grid = seed[::CELL, ::CELL, ::CELL]
    if not np.array_equal(expand(grid), seed):
        raise ValueError("Seed varies inside a cell")
    return ct, seed, expand(carry(left, right, ct, grid))


def expand(grid):
    return grid.repeat(CELL, 0).repeat(CELL, 1).repeat(CELL, 2)


class Review:
    """Two OME-Zarr crops with identical coordinates and reversible support."""

    scan = FINE
    bands = ("3C",)
    mode = "carry"

    def __init__(self, source, y, x, propose):
        self.shape = source.shape
        self.box = np.s_[
            START:STOP, y * SIDE : (y + 1) * SIDE, x * SIDE : (x + 1) * SIDE
        ]
        self.ct, self.seed, self.refined = masks(source, START, y, x, propose)
        self.before = stack(source, False, START, STOP, y, x)

    def blocks(self, box):
        if box != self.box:
            raise ValueError("Use the selected 3C tile")
        gate = self.seed if self.mode == "scrolllab" else self.refined
        flags = np.where(gate, np.where(self.seed, 2, 3), 0)
        after, labels = repair_plane_stack(self.before, self.ct, flags)
        yield np.s_[:, :, :], Crop(self.before, after, labels)

    def write(self, folder):
        folder.mkdir(parents=True, exist_ok=False)
        for self.mode in ("scrolllab", "carry"):
            export(self, self.box, folder / (self.mode + ".zarr"), view=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scrolllab", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--tile", type=int, nargs=2, metavar=("Y", "X"), default=(31, 59))
    cli.add_argument("--cache", type=Path, default=Path(".cache/overlay"))
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    src = Remote(FINE, args.cache, args.offline)
    Review(src, *args.tile, scrolllab(args.scrolllab)).write(args.output)
