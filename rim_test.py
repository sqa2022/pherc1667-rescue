"""Withhold nine native slices at each site in a stratified edge panel."""

import argparse
import csv
from pathlib import Path

import numpy as np

from contour import STEP, shared_core
from learn import training_windows
from new_panel import positions, study
from rescue import COARSE, FINE, SIDE
from source import Remote
from traces import Ranges
from verify import plan

INTERVALS = {COARSE: ((3710, 4094), (5248, 5504)), FINE: ((3324, 3708), (12800, 13052))}
FRESH = {
    COARSE: ((1790, 2174), (5886, 6270), (7166, 7550), (8446, 8830)),
    FINE: ((4348, 4860), (8700, 9084), (14332, 14844), (23292, 23548)),
}
LONG = {FINE: tuple((a, a + 512) for a in (4348, 5372, 6100, 7548, 14332, 14844))}
RADII = (0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 8, 12)
PANELS = {
    "original": (INTERVALS, 935041, 4),
    "fresh": (FRESH, 645932, 3),
    "long": (LONG, 131026, 4),
    "repeat": (LONG, 279133, 2),
}


def reserve(src, panel="original"):
    """Use only flank masks to stratify. Exclude earlier XY tiles."""
    used = {(y, x) for *_, y, x in plan(src, {"holdout32", "confirm48"})}
    used.update((y, x) for *_, y, x in positions(src))
    if panel not in PANELS:
        raise ValueError("Unknown panel")
    for name in PANELS:
        cases = draw(src, name, used)
        if name == panel:
            yield from cases
            return
        used.update((y, x) for *_, y, x in cases)


def draw(src, panel, used):
    ny, nx = np.asarray(src.shape[1:]) // SIDE
    intervals, seed, repeats = PANELS[panel]
    rng = np.random.default_rng(seed)
    for a, b in intervals.get(src.scan, ()):
        lo = a // STEP - 1
        hi = (b + STEP - 1) // STEP
        if any(u - 1 <= hi and v >= lo for u, v in training_windows(src.scan)):
            raise ValueError("Touches a training window")
        core = shared_core(
            src.preview(False, lo, lo + 1)[0], src.preview(False, hi, hi + 1)[0]
        )
        depth = np.median(core[: ny * 4, : nx * 4].reshape(ny, 4, nx, 4), axis=(1, 3))
        height = np.arange(a + 4, b - 4)
        if panel in ("long", "repeat"):
            height = height[(height >= a + 160) & (height < b - 160)]
        height = height[(height % SIDE >= 4) & (height % SIDE < SIDE - 4)]
        height = height[(abs(height - 3902) > 8) & (abs(height - 3516) > 8)]
        for y, x in used:
            depth[y, x] = np.inf
        for radius in RADII * repeats:
            cost = abs(depth - radius)
            choices = np.argwhere(cost <= cost.min() + 0.25)
            y, x = map(int, choices[rng.integers(len(choices))])
            if not np.isfinite(cost[y, x]):
                raise ValueError("No unused location")
            used.add((y, x))
            depth[y, x] = np.inf
            yield a, b, int(rng.choice(height)), y, x


def run(sources, out, panel="original"):
    with out.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "scan",
                "start",
                "stop",
                "center",
                "y",
                "x",
                "mode",
                "reference",
                "correct",
                "wrong",
            ]
        )
        for src in sources:
            for r in study(Ranges(src), reserve(src, panel)):
                writer.writerow(r)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--panel", choices=PANELS, default="original")
    args = cli.parse_args()
    run(
        [Remote(s, args.cache, args.offline) for s in PANELS[args.panel][0]],
        args.output,
        args.panel,
    )
