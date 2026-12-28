"""Withhold nine native slices at each of 160 sites in four protected intervals."""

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
RADII = (0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 8, 12)


def reserve(src):
    """Use only flank masks to stratify. No raw volume or model output."""
    used = {(y, x) for *_, y, x in plan(src, {"holdout32", "confirm48"})}
    used.update((y, x) for *_, y, x in positions(src))
    ny, nx = np.asarray(src.shape[1:]) // SIDE
    rng = np.random.default_rng(935041)
    for a, b in INTERVALS[src.scan]:
        lo = a // STEP - 1
        hi = (b + STEP - 1) // STEP
        if any(u - 1 <= hi and v >= lo for u, v in training_windows(src.scan)):
            raise ValueError("Touches a training window")
        core = shared_core(
            src.preview(False, lo, lo + 1)[0], src.preview(False, hi, hi + 1)[0]
        )
        depth = np.median(core[: ny * 4, : nx * 4].reshape(ny, 4, nx, 4), axis=(1, 3))
        height = np.arange(a + 4, b - 4)
        height = height[(height % SIDE >= 4) & (height % SIDE < SIDE - 4)]
        height = height[(abs(height - 3902) > 8) & (abs(height - 3516) > 8)]
        for y, x in used:
            depth[y, x] = np.inf
        for radius in RADII * 4:
            cost = abs(depth - radius)
            choices = np.argwhere(cost <= cost.min() + 0.25)
            y, x = map(int, choices[rng.integers(len(choices))])
            if not np.isfinite(cost[y, x]):
                raise ValueError("No unused location")
            used.add((y, x))
            depth[y, x] = np.inf
            yield a, b, int(rng.choice(height)), y, x


def run(sources, out):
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
            for r in study(Ranges(src), reserve(src)):
                writer.writerow(r)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    run([Remote(s, args.cache, args.offline) for s in (COARSE, FINE)], args.output)
