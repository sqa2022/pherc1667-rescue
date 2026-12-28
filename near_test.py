"""Stress the change within five layers of a fine-scan flank."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from boundary import CASES
from contour import STEP, coherent, corners
from learn import training_windows
from new_panel import positions
from rescue import FINE, SIDE
from rim_test import reserve
from source import Remote
from traces import Ranges
from verify import evidence, plan

INTERVALS = (
    (3324, 3708),
    (4348, 4860),
    (5372, 5884),
    (8700, 9084),
    (10492, 10876),
    (12800, 13312),
    (14332, 14844),
    (16252, 16508),
    (16892, 17276),
    (18684, 18940),
    (19964, 20348),
    (22140, 22524),
)


def shortlist(added, start, stop, used):
    """Most newly accepted half cells per plane, one site per XY tile."""
    half = STEP // 2
    n = SIDE // half
    sy, sx = np.asarray(added.shape[1:]) // n
    height = STEP * (start // STEP) + np.arange(len(added)) * half + half // 2
    scores = added[:, : sy * n, : sx * n].reshape(len(added), sy, n, sx, n).sum((2, 4))
    scores[(height < start + 4) | (height >= stop - 4)] = 0
    for y, x in used:
        scores[:, y, x] = 0
    gain = scores.max(0)
    layer = scores.argmax(0)
    for k in np.argsort(-gain.ravel(), kind="stable")[:10]:
        y, x = map(int, np.unravel_index(k, gain.shape))
        if not gain[y, x]:
            break
        used.add((y, x))
        yield int(height[layer[y, x]]), y, x, int(gain[y, x])


def cases(src):
    used = {(y, x) for *_, y, x in plan(src, {"holdout32", "confirm48"})}
    used.update((y, x) for *_, y, x in positions(src))
    used.update((y, x) for a, b, y, x, *_ in CASES)
    for panel in ("original", "fresh", "long", "repeat"):
        used.update((y, x) for *_, y, x in reserve(src, panel))
    for a, b in INTERVALS:
        if any(
            u - 1 <= (b + STEP - 1) // STEP and v >= a // STEP - 1
            for u, v in training_windows(src.scan)
        ):
            raise ValueError("Overlap with fitting window")
        ctx, risk = evidence(src, a, b)
        base = coherent(src.scan, ctx, risk)
        prior = corners(src.scan, ctx, risk, base, near=False)
        added = corners(src.scan, ctx, risk, base) > prior
        for z, y, x, n in shortlist(added, a, b, used):
            j = z // 16 - 2 * (a // 32)
            if min(j // 2, len(risk) - 1 - j // 2) >= 5:
                raise ValueError("Test site outside flank region")
            key = (j, slice(8 * y, 8 * y + 8), slice(8 * x, 8 * x + 8))
            yield (a, b, z, y, x, n), (prior[key] > 0).copy(), added[key].copy()


def run(src, out):
    reader = Ranges(src)
    # Fix the entire list before opening any withheld native plane.
    jobs = list(cases(src))

    def count(job):
        record, prior, added = job
        z, y, x = record[2:5]
        truth = reader.strip(False, z, y, x)
        donor = src.scan.window(reader.strip(True, z, y, x))

        def hits(mask):
            proposed = mask.repeat(16, 0).repeat(16, 1) & (donor > 0)
            return np.count_nonzero(proposed & (donor == truth)), np.count_nonzero(
                proposed & (donor != truth)
            )

        return [*record, *hits(prior), *hits(added), np.count_nonzero(truth)]

    with out.open("x", newline="") as f, ThreadPoolExecutor(4) as pool:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "start",
                "stop",
                "center",
                "y",
                "x",
                "cells",
                "old",
                "old_wrong",
                "extra",
                "extra_wrong",
                "reference",
            ]
        )
        w.writerows(pool.map(count, jobs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    run(Remote(FINE, args.cache, args.offline), args.output)
