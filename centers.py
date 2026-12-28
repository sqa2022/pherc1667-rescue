"""Check registered letter centers on the 7.91 µm scan, using a local CSV."""

import argparse
import csv
from pathlib import Path

import numpy as np

from overlay import Overlay
from rescue import BANDS, COARSE
from source import Remote
from verify import MODES


def centers(source, table):
    with Path(table).open(encoding="utf8") as f:
        p = np.array(
            [[float(r[key + "_791um"]) for key in "zyx"] for r in csv.DictReader(f)]
        )
    _, a, b = BANDS["7A"]
    z = p[:, 0]
    # Select on the published continuous coordinate, then sample nearest.
    coords = np.floor(p[(z >= a) & (z < b)] + 0.5).astype(int)
    for mode in (*MODES, "coherent", "refined"):
        patch = Overlay(source, mode).points(coords)
        yield (
            mode,
            len(coords),
            int(np.count_nonzero(patch.before)),
            int(np.count_nonzero(patch.after)),
            int(np.count_nonzero(patch.after >= 64)),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    print("mode rows original_nonzero nonzero at_least_64")
    for record in centers(Remote(COARSE, args.cache, args.offline), args.csv):
        print(*record)
