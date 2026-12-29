"""Compare repairs on intact intervals of the PHerc1667 3.24 micron scan."""

import argparse
import csv
from pathlib import Path

import numpy as np

from contour import STEP
from overlay import Overlay
from rescue import FINE, SIDE
from source import Remote

PLAN = Path(__file__).with_name("results") / "flank-plan.csv"


class Hidden:
    """Remove the whole interval from both masked inputs to a reader."""

    def __init__(self, source, start, stop):
        self.source = source
        self.scan, self.shape = source.scan, source.shape
        self.start, self.stop = start, stop

    def tile(self, raw, coord):
        data = self.source.tile(raw, coord)
        z = coord[0] * SIDE
        if not raw and z < self.stop and z + SIDE > self.start:
            data = data.copy()
            data[max(0, self.start - z) : self.stop - z] = 0
        return data

    def preview(self, raw, begin, end):
        if not raw and begin * STEP < self.stop and end * STEP > self.start:
            raise ValueError("Masked preview intersects the hidden interval")
        return self.source.preview(raw, begin, end)


def stack(source, raw, lo, hi, y, x):
    pieces = []
    for k in range(lo // SIDE, (hi - 1) // SIDE + 1):
        tile = source.tile(raw, (k, y, x))
        pieces.append(tile[max(0, lo - k * SIDE) : hi - k * SIDE])
    return np.concatenate(pieces)


def baselines(source, start, stop, y, x):
    """Direct conversion and ScrollLab's 12/16 test on the two visible faces."""
    left = np.count_nonzero(stack(source, False, start - 16, start, y, x), axis=0)
    right = np.count_nonzero(stack(source, False, stop, stop + 16, y, x), axis=0)
    direct = FINE.window(stack(source, True, start, stop, y, x))
    return direct, np.minimum(left, right) >= 12


def report(source, panel, start, stop, y, x, readers):
    box = np.s_[start:stop, y * SIDE : (y + 1) * SIDE, x * SIDE : (x + 1) * SIDE]
    base, candidates = (reader.read(box) for reader in readers)
    if base.before.any() or candidates.before.any():
        raise ValueError("Control still visible")
    np.testing.assert_array_equal(
        np.where(candidates.labels == 3, 0, candidates.after), base.after
    )

    direct, guard = baselines(source, start, stop, y, x)
    truth = stack(source, False, start, stop, y, x)
    reference = np.count_nonzero(truth)
    for method, data in [
        ("direct", direct),
        ("12/16", direct * guard),
        ("refined", base.after),
        ("flank", candidates.after),
    ]:
        correct = np.count_nonzero((data > 0) & (data == truth))
        fills = np.count_nonzero((data > 0) & (truth == 0))
        changed = np.count_nonzero((data > 0) & (truth > 0) & (data != truth))
        yield panel, start, stop, y, x, method, reference, correct, fills, changed


def run(source, out, panel=None):
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "panel",
            "start",
            "stop",
            "y",
            "x",
            "method",
            "reference",
            "correct",
            "fills",
            "changed",
        ]
    )
    previous = None
    with PLAN.open() as f:
        for group, a, b, y, x in list(csv.reader(f))[1:]:
            if panel and panel != group:
                continue
            start, stop = int(a), int(b)
            if previous != (start, stop):
                previous = start, stop
                hidden = Hidden(source, start, stop)
                readers = [
                    Overlay(hidden, mode, [previous]) for mode in ("refined", "flank")
                ]
            writer.writerows(
                report(source, group, start, stop, int(y), int(x), readers)
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cache", type=Path, default=Path(".cache/overlay"))
    cli.add_argument("--offline", action="store_true")
    cli.add_argument(
        "--panel",
        choices=[
            "edge",
            "interior",
            "pilot",
            "validation",
            "confirmation",
            "replication",
            "boundary",
        ],
    )
    args = cli.parse_args()
    with args.output.open("x", newline="") as out:
        run(Remote(FINE, args.cache, args.offline), out, args.panel)
