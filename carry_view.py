"""Link w011 samples to the XY scan, at 3C and in an intact hidden control."""

import argparse
import base64
import json
import zlib
from pathlib import Path

import numpy as np

from carry_check import surface_grid
from carry_crop import START, masks, scrolllab
from flank_check import stack
from flank_surface import sample, surface
from rescue import FINE, SIDE
from source import Remote
from traces import Ranges


def pack(array):
    return base64.b64encode(zlib.compress(array.tobytes(), 4)).decode("ascii")


def example(source, mesh, propose, start, y, center):
    x = 59
    origin = [start, y * SIDE, x * SIDE]
    ct, base, expanded = masks(source, start, y, x, propose)
    planes = [ct * base, ct * expanded, ct]
    if start != START:
        planes.append(stack(source, False, start, start + SIDE, y, x))
    grid, valid = surface_grid(mesh, center, origin)
    # Keep the chart rectangular, with a sentinel for blanks or rejected edges.
    rows, cols = np.nonzero(valid)
    if rows.size == 0:
        raise ValueError("No eligible w011 surface")
    rect = np.s_[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    grid, valid = grid[rect], valid[rect]
    xyz = np.full(grid.shape, 255, dtype="u1")
    xyz[valid] = np.rint(grid[valid]).astype("u1")
    rendered = []
    for plane in planes:
        image = np.zeros(valid.shape, dtype="u1")
        image[valid] = np.rint(sample(plane, grid[valid])).astype("u1")
        rendered.append(pack(image))
    return {
        "origin": origin,
        "width": valid.shape[1],
        "height": valid.shape[0],
        "center": center,
        "coords": pack(xyz),
        "surfaces": rendered,
        "volumes": [pack(v) for v in planes],
    }


def build(source, propose, folder):
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(folder)
    mesh = surface(Ranges(source)).reshape(56, 22090, 3)
    template = Path(__file__).with_name("carry.html").read_text(encoding="utf8")
    folder.mkdir(parents=True)
    for name, start, y, center in (
        ("index", START, 31, 386),
        ("control", 11284, 28, 410),
    ):
        data = example(source, mesh, propose, start, y, center)
        with (folder / (name + ".html")).open("x", encoding="utf8") as f:
            f.write(
                template.replace(
                    "/*DATA*/null", json.dumps(data, separators=(",", ":"))
                )
            )

    with (folder / "coverage.csv").open("x") as f:
        print("y,x,vertices,direct,scrolllab,carry", file=f)
        for y, x in ((31, 59), (32, 59), (31, 22)):
            ct, base, expanded = masks(source, START, y, x, propose)
            q = mesh.reshape(-1, 3) - [START, SIDE * y, SIDE * x]
            q = q[((q >= 0) & (q < SIDE - 1)).all(-1)]
            counts = [
                np.count_nonzero(sample(ct * gate, q))
                for gate in (True, base, expanded)
            ]
            print(y, x, len(q), *counts, sep=",", file=f)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scrolllab", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cache", type=Path, default=Path(".cache/overlay"))
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    build(
        Remote(FINE, args.cache, args.offline), scrolllab(args.scrolllab), args.output
    )
