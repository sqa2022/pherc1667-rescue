"""Ninety-six nine-slice controls, sampled by clearance from the flanks."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from contour import shared_core, stride
from rescue import COARSE, FINE, SIDE
from source import Remote
from traces import Ranges
from verify import plan, surfaces, tile_mask


def positions(source):
    # Keep all locations away from the two previous margin panels.
    used = set()
    intervals = set()
    for group, a, b, _, _, y, x in plan(source, {"holdout32", "confirm48"}):
        used.add((y, x))
        if group in ("holdout32", "confirm48"):
            intervals.add((a, b))
    rng = np.random.default_rng(731902)
    ny, nx = np.array(source.shape[1:]) // SIDE
    for a, b in sorted(intervals):
        lo = a // 32 - 1
        hi = (b + 31) // 32
        core = shared_core(
            source.preview(False, lo, lo + 1)[0], source.preview(False, hi, hi + 1)[0]
        )
        depth = np.median(core[: ny * 4, : nx * 4].reshape(ny, 4, nx, 4), axis=(1, 3))
        heights = np.arange(a + 4, b - 4)
        heights = heights[(heights % SIDE >= 4) & (heights % SIDE < SIDE - 4)]
        for radius in [0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 12]:
            for y, x in used:
                depth[y, x] = np.inf
            distance = abs(depth - radius)
            candidates = np.argwhere(distance <= distance.min() + 0.25)
            y, x = map(int, candidates[rng.integers(len(candidates))])
            used.add((y, x))
            yield a, b, int(rng.choice(heights)), y, x


def study(reader, cases=None):
    source = reader.source

    def collect(t):
        _, _, z, y, x = t
        ref = reader.strip(False, z, y, x)
        donor = source.scan.window(reader.strip(True, z, y, x))
        return ref, donor

    cases = list(positions(source) if cases is None else cases)
    previous = None
    with ThreadPoolExecutor(4) as pool:
        for case, inputs in zip(cases, pool.map(collect, cases), strict=True):
            a, b, z, y, x = case
            if previous != (a, b):
                fields = surfaces(source, a, b)
                previous = a, b
            ref, donor = inputs
            planes = np.arange(z - 4, z + 5)
            for mode, field in fields.items():
                step = stride(mode)
                active = tile_mask(field, mode, a, planes, y, x)
                hit = active.repeat(step, 1).repeat(step, 2) & (donor > 0)
                right = np.count_nonzero(hit & (donor == ref))
                wrong = np.count_nonzero(hit & (donor != ref))
                yield (
                    source.scan.name[:14],
                    a,
                    b,
                    z,
                    y,
                    x,
                    mode,
                    np.count_nonzero(ref),
                    right,
                    wrong,
                )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    opts = cli.parse_args()
    with opts.output.open("x", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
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
        for scan in [COARSE, FINE]:
            w.writerows(study(Ranges(Remote(scan, opts.cache, opts.offline))))
