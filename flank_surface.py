"""Compare coverage of the w011 surface inside the real 3C gap."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from flank_check import baselines
from overlay import Overlay
from rescue import BANDS, FINE, SIDE
from source import Remote
from traces import Ranges

MESH = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/segments/"
    "20260612121456-w011_20260108140509268_merged_v4_flatboi_straightened_v4/mesh/"
    "20260612121456-on-20231107190228-3.24um.tifxyz"
)


def surface(ranges):
    # ScrollLab's w011 panel uses rows 850 through 905 of these float32 TIFFs.
    row_bytes = 22090 * 4
    coords = []
    for axis in "zyx":
        data = ranges.part(
            f"w011-324-850-906-{axis}",
            f"{MESH}/{axis}.tif",
            8 + 850 * row_bytes,
            56 * row_bytes,
        )
        coords.append(np.frombuffer(data, "<f4"))
    return np.stack(coords, axis=1).astype(float)


def sample(image, points):
    return map_coordinates(image, points.T, order=1, output=float, prefilter=False)


def run(source, points, output):
    reader = Overlay(source, "flank")
    _, start, stop = BANDS["3C"]
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["y", "x", "vertices", "direct", "12/16", "refined", "flank"])
    for y, x in [(31, 59), (32, 59), (31, 22)]:
        origin = np.array([start, y * SIDE, x * SIDE])
        end = origin + [stop - start, SIDE, SIDE]
        # Keep every interpolation corner within the gap and the selected tile.
        valid = ((points >= origin) & (points < end - 1)).all(axis=1)
        local = points[valid] - origin
        crop = reader.read(tuple(slice(i, j) for i, j in zip(origin, end)))
        if crop.before.any():
            raise ValueError("Expected a blank 3C column")
        values, guard = baselines(source, start, stop, y, x)
        supported = sample(~guard, local[:, 1:]) == 0
        direct = sample(values, local) > 0
        refined = np.where(crop.labels == 3, 0, crop.after)
        writer.writerow(
            [
                y,
                x,
                len(local),
                direct.sum(),
                (direct & supported).sum(),
                (sample(refined, local) > 0).sum(),
                (sample(crop.after, local) > 0).sum(),
            ]
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cache", type=Path, default=Path(".cache/overlay"))
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    src = Remote(FINE, args.cache, args.offline)
    with args.output.open("x", newline="") as out:
        run(src, surface(Ranges(src)), out)
