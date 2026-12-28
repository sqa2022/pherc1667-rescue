"""Replay native-coordinate controls, counting every proposed byte."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from contour import (
    STEP,
    Context,
    Forest,
    coherent,
    corners,
    decide,
    preview_float,
    stride,
    taper,
)
from holdout import confirmation, locations
from rescue import COARSE, FINE, SIDE
from source import Remote

HERE = Path(__file__).parent
MODES = ("core", "wide", "guarded", "reach")


def plan(source, studies):
    i = int(source.scan == FINE)
    with (HERE / "panel.csv").open() as f:
        for study, scan, *coords in list(csv.reader(f))[1:]:
            if int(scan) == i:
                yield study, *map(int, coords)
    if "holdout32" in studies:
        for a, b, y, x in locations(source):
            yield "holdout32", a, b, a, b, y, x
    if "confirm48" in studies:
        for a, b, y, x in confirmation(source):
            yield "confirm48", a, b, a, b, y, x


def evidence(source, a, b):
    left = a // STEP - 1
    right = (b + STEP - 1) // STEP
    preview = source.preview
    raw = preview_float(source.scan, preview(True, left, right + 1))
    ctx = Context(
        preview(False, left, left + 1)[0], preview(False, right, right + 1)[0], raw
    )
    forest = Forest(
        HERE / "models" / (source.scan.name.split("-")[0] + ".json"), source.scan
    )
    return ctx, forest.field(ctx)[1:-1]


def surfaces(source, a, b, model=None):
    ctx, risk = evidence(source, a, b)
    surfaces = {k: decide(source.scan, ctx.core, risk, k) for k in MODES}
    surfaces["coherent"] = coherent(source.scan, ctx, risk)
    surfaces["corners"] = corners(source.scan, ctx, risk, surfaces["coherent"])
    surfaces["refined"] = taper(source.scan, ctx.core, surfaces["corners"])
    if model is not None and source.scan == FINE:
        from rim_context import extend, neighbourhood

        surfaces["context"] = extend(
            ctx, risk, surfaces["refined"], neighbourhood(model, ctx)
        )
    return surfaces


def tile_mask(field, mode, a, z, y, x):
    """Support in a full XY tile, at the native Z positions requested."""
    step = stride(mode)
    n = SIDE // step
    k = z // step - (a // STEP) * (STEP // step)
    return field[k, n * y : n * (y + 1), n * x : n * (x + 1)] > 0


def evaluate(source, a, z0, z1, y, x, maps):
    # All support decisions precede any read of the withheld masked region.
    total = 0
    counts = {k: [0, 0] for k in maps}
    # Count once per native half cell, even for the coarser modes.
    half = STEP // 2
    n = SIDE // half

    def by_cell(values):
        return np.count_nonzero(values.reshape(-1, n, half, n, half), axis=(2, 4))

    for cz in range(z0 // SIDE, (z1 - 1) // SIDE + 1):
        tile = cz, y, x
        z = np.arange(max(z0, cz * SIDE), min(z1, cz * SIDE + SIDE))
        raw = source.scan.window(source.tile(True, tile)[z % SIDE])
        ref = source.tile(False, tile)[z % SIDE]
        if ref.shape[1:] != (SIDE, SIDE):
            raise ValueError("Only complete XY tiles in the control plan")
        total += np.count_nonzero(ref)
        correct = (raw > 0) & (raw == ref)
        wrong = (raw > 0) & (raw != ref)

        right = by_cell(correct)
        errors = by_cell(wrong)
        for name, field in maps.items():
            active = tile_mask(field, name, a, z, y, x)
            if stride(name) != half:
                active = active.repeat(2, 1).repeat(2, 2)
            counts[name][0] += int(right[active].sum())
            counts[name][1] += int(errors[active].sum())
    for mode, (matched, added) in counts.items():
        yield mode, total, matched, added, total - matched


def replay(sources, output, studies, model=None):
    totals = defaultdict(lambda: np.zeros(5, dtype=np.int64))
    with output.open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            [
                "study",
                "scan",
                "start",
                "stop",
                "z0",
                "z1",
                "y",
                "x",
                "method",
                "reference",
                "correct",
                "wrong",
                "missed",
            ]
        )
        for s in sources:
            groups = defaultdict(list)
            for study, a, b, *case in plan(s, studies):
                if study in studies:
                    groups[a, b].append((study, *case))
            for (a, b), cases in sorted(groups.items()):
                fields = surfaces(s, a, b, model)
                for study, z0, z1, y, x in cases:
                    for mode, *counts in evaluate(s, a, z0, z1, y, x, fields):
                        writer.writerow(
                            [study, s.scan.name[:14], a, b, z0, z1, y, x, mode, *counts]
                        )
                        totals[study, mode] += [1, *counts]
                print(s.scan.microns, a, len(cases), flush=True)
                out.flush()
    print("panel mode: cases reference correct wrong missed")
    for key, nums in sorted(totals.items()):
        print(*key, *nums)
    return totals


def optional_model(path):
    if path is None:
        return None
    from rim_context import load

    return load(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--context", type=Path)
    names = ["bands40", "columns110", "extra8", "holdout32", "confirm48"]
    p.add_argument("--panels", nargs="+", choices=names, default=names)
    args = p.parse_args()
    sources = [Remote(s, args.cache, args.offline) for s in [COARSE, FINE]]
    replay(sources, args.output, args.panels, optional_model(args.context))
