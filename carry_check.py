"""Compare a ScrollLab checkout with and without Carry on real hidden slabs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

from carry_crop import HISTORY, masks, scrolllab
from flank_check import PLAN, stack
from flank_surface import surface
from rescue import FINE, SIDE
from source import Remote
from traces import Ranges

EDGE = PLAN.with_name("carry-plan.csv")
FIELDS = [
    "panel",
    "start",
    "y",
    "x",
    "center",
    "method",
    "voxels",
    "correct",
    "false_fills",
    "samples",
    "positive",
    "exact",
    "surface_fills",
    "lost",
]


def surface_grid(mesh, center, origin):
    """Use the w011 grid and the four-edge eligibility test in full_depth.py."""
    patch = mesh[:, center - 6 : center + 7] - origin
    uv = np.indices((1101, 241)) / 20
    p = np.stack(
        [map_coordinates(t, uv, order=1) for t in patch.transpose(2, 0, 1)], -1
    )
    v, u = (np.linalg.norm(np.diff(patch, axis=k), axis=-1) for k in (0, 1))
    i, j = np.minimum(uv.astype(int), np.array([54, 11])[:, None, None])
    ok = ((p >= 0) & (p < SIDE - 1)).all(-1)
    for length in (v[i, j], v[i, j + 1], u[i, j], u[i + 1, j]):
        ok &= (length > 10) & (length < 26)
    return p, ok


def points(mesh, center, origin, offsets=False):
    p, ok = surface_grid(mesh, center, origin)
    yield "mesh", p[ok]
    if offsets:
        # ScrollLab takes the cross product in XYZ. This array is ZYX.
        normal = np.cross(*np.gradient(p[..., ::-1], axis=(0, 1)))[..., ::-1]
        length = np.linalg.norm(normal, axis=-1)
        normal /= np.maximum(length[..., None], 1e-12)
        for offset in (-4, -2, 2, 4, "normal-3", "normal+3"):
            if isinstance(offset, str):
                shifted = p + normal * int(offset[-2:])
                keep = ok & (length > 1e-12)
            else:
                shifted = p + [0, 0, offset]
                keep = ok
            inside = ((shifted >= 0) & (shifted < SIDE - 1)).all(-1)
            yield str(offset), shifted[keep & inside]


def windows(panel, folder):
    if panel in ("surface", "offsets"):
        rows = json.loads((folder / "boundary_expected.json").read_text())
        for r in rows:
            if "excluded" in r or (panel == "offsets" and "offsets" not in r):
                continue
            name = r["group"]
            shift = int(name[5:]) if name.startswith("shift") else 0
            start = r["z0"] * SIDE + HISTORY + shift
            yield name, start, r["y"], r["x"], r
    else:
        with (PLAN if panel == "development" else EDGE).open() as f:
            for group, a, b, y, x in list(csv.reader(f))[1:]:
                if group in ("pilot", "validation"):
                    group = "development"
                if group == panel and int(a) % 8 == 4:
                    if int(b) - int(a) != SIDE:
                        raise ValueError("Bad window length")
                    yield panel, int(a), int(y), int(x), None


def compare(source, propose, case, mesh=None, offsets=False):
    panel, start, y, x, row = case
    ct, base, updated = masks(source, start, y, x, propose)
    truth = stack(source, False, start, start + SIDE, y, x)
    n = np.count_nonzero(truth)
    if np.any((truth > 0) & (ct != truth)):
        raise ValueError("Source and reference disagree on the intensity window")

    grids = []
    center = row["center"] if row else ""
    if row:
        for key, q in points(mesh, center, [start, y * SIDE, x * SIDE], offsets):
            if offsets and key == "mesh":
                continue
            ref = map_coordinates(truth, q.T, order=1, output=np.float32)
            grids.append((key, q, ref))
    previous = {}
    for name, gate in (("ScrollLab", base), ("Carry", updated)):
        result = ct * gate
        correct = np.count_nonzero((truth > 0) & gate)
        false = np.count_nonzero((truth == 0) & (result > 0))
        prefix = (panel, start, y, x, center, name)
        if not grids:
            yield *prefix, n, correct, false, *[""] * 5
        for key, q, ref in grids:
            positive = np.count_nonzero(ref)
            pred = map_coordinates(result, q.T, order=1, output=np.float32)
            exact = (ref > 0) & (ref == pred)
            hits = np.count_nonzero(exact)
            fills = np.count_nonzero((ref == 0) & (pred > 0))
            if name == "ScrollLab":
                previous[key] = exact
                if offsets:
                    baseline = row["offsets"][key]["boundary"]
                    counts = (baseline["n"], baseline["positive"])
                else:
                    baseline = row["boundary"]
                    counts = (row["n"], row["positives"])
                    if (n - correct, false) != (
                        baseline["voxel_misses"],
                        baseline["voxel_fills"],
                    ):
                        raise ValueError(f"Volume mismatch at {panel}/{center}")
                if (len(q), positive, hits, fills) != (
                    *counts,
                    baseline["exact"],
                    baseline["fill"],
                ):
                    raise ValueError(f"Surface mismatch at {panel}/{center}/{key}")
            scores = (
                len(q),
                positive,
                hits,
                fills,
                np.count_nonzero(previous[key] & ~exact),
            )
            if offsets:
                yield *prefix, key, *scores
            else:
                yield *prefix, n, correct, false, *scores


def run(source, panel, folder, out):
    propose = scrolllab(folder)
    mesh = None
    if panel in ("surface", "offsets"):
        mesh = surface(Ranges(source)).reshape(56, 22090, 3)
    writer = csv.writer(out, lineterminator="\n")
    off = panel == "offsets"
    writer.writerow(FIELDS[:6] + ["offset"] + FIELDS[9:] if off else FIELDS)
    for case in windows(panel, folder):
        writer.writerows(compare(source, propose, case, mesh, off))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "panel", choices=["surface", "offsets", "development", "transfer", "confirm"]
    )
    cli.add_argument("scrolllab", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cache", type=Path, default=Path(".cache/overlay"))
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    src = Remote(FINE, args.cache, args.offline)
    with args.output.open("x", newline="") as out:
        run(src, args.panel, args.scrolllab, out)
