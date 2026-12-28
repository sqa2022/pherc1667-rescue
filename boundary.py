"""Replay the six positions from Wierenga's BOUNDARY.md on the 3.24 µm scan."""

import argparse
import csv
from pathlib import Path

import numpy as np

from contour import stride
from rescue import FINE, SIDE
from source import Remote
from verify import optional_model, surfaces, tile_mask

# Chosen by median clearance on flanks buffered by two preview cells.
# Last two counts are reference positives and donor errors from
# NicholasWierenga/vesuvius-pherc1667-profiles, evidence/boundary.json.
CASES = [
    (7036, 7292, 20, 9, 4124031, 0),
    (7036, 7292, 32, 57, 3948543, 0),
    (12796, 13308, 13, 37, 5203475, 3183766),
    (12796, 13308, 53, 15, 8214284, 60920),
    (16764, 16892, 32, 52, 383966, 1712999),
    (16764, 16892, 21, 15, 1956193, 0),
]


def read(src, raw, z, y, x):
    return np.concatenate(
        [
            src.tile(raw, (int(k), y, x))[z[z // SIDE == k] % SIDE]
            for k in np.unique(z // SIDE)
        ]
    )


def counts(values, truth):
    def tiles(a):
        return a.reshape(-1, 16, 8, 16, 8).any((2, 4))

    def full(t):
        return t.reshape(-1, 32, 16, 16)[:, 12:21].all(1)

    live, target = tiles(values), tiles(truth)
    proposed, wanted = full(live), full(target)
    match = values == truth
    same = match.reshape(-1, 32, SIDE, SIDE)[:, 12:21].all(1)
    complete = (proposed & wanted).repeat(8, 1).repeat(8, 2)
    return [
        np.count_nonzero(match & (truth > 0)),
        np.count_nonzero((~match) & (values > 0)),
        np.count_nonzero(live & ~target),
        np.count_nonzero(same & complete),
        64 * np.count_nonzero(proposed & ~wanted),
    ]


def run(src, path, model=None):
    last = None
    with path.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "start",
                "stop",
                "y",
                "x",
                "mode",
                "reference",
                "correct",
                "wrong",
                "false_tiles",
                "profiles",
                "false_profiles",
            ]
        )
        for a, b, y, x, n, bad in CASES:
            if last != a:
                fields = surfaces(src, a, b, model)
                last = a
            z = np.arange(a, b)
            donor = src.scan.window(read(src, True, z, y, x))
            truth = read(src, False, z, y, x)
            if (
                np.count_nonzero(truth) != n
                or np.count_nonzero((donor != truth) & (donor > 0)) != bad
            ):
                raise ValueError("Scan or control locations differ from the reference")
            writer.writerow([a, b, y, x, "donor", n, *counts(donor, truth)])
            for mode, field in fields.items():
                keep = tile_mask(field, mode, a, z, y, x)
                step = stride(mode)
                result = np.where(keep.repeat(step, 1).repeat(step, 2), donor, 0)
                writer.writerow([a, b, y, x, mode, n, *counts(result, truth)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--context", type=Path)
    args = parser.parse_args()
    run(Remote(FINE, args.cache, args.offline), args.output, optional_model(args.context))
