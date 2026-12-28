"""Look for edge conflicts on whole control slabs using the masked preview."""

import argparse
import csv
from pathlib import Path

from contour import STEP, preview_float, stride
from learn import RESERVED
from rescue import COARSE, FINE
from source import Remote
from verify import surfaces


def slabs(scan):
    length = 384 if scan == COARSE else 512
    for start, stop in RESERVED[scan]:
        for a in range(start, stop, length):
            b = min(a + length, stop)
            if b - a >= 128:
                yield a, b


def footprint(mode, field):
    """Flag every preview cell with any selected octant."""
    n = STEP // stride(mode)
    z, y, x = (d // n for d in field.shape)
    return field.reshape(z, n, y, n, x, n).any(axis=(1, 3, 5))


def rows(src):
    for a, b in slabs(src.scan):
        maps = surfaces(src, a, b)
        # Omit both mixed bins at the ends. Use only complete hidden bins.
        left = a // STEP + 1
        right = (b + STEP - 1) // STEP - 1
        truth = src.preview(False, left, right)
        donor = preview_float(src.scan, src.preview(True, left, right))
        for mode, field in maps.items():
            keep = footprint(mode, field)[1:-1]
            yield [
                src.scan.name[:14],
                a,
                b,
                mode,
                keep.sum(),
                (keep & (truth == 0) & (donor > 0)).sum(),
                (keep & (donor - truth > 10)).sum(),
            ]


def run(sources, out):
    with out.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ["scan", "start", "stop", "mode", "touched", "empty", "large_difference"]
        )
        for src in sources:
            writer.writerows(rows(src))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    run([Remote(s, args.cache, args.offline) for s in (COARSE, FINE)], args.output)
