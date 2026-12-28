"""Read back native controls at the largest discrepancies in new preview support."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

import numpy as np

from context_score import save
from contour import STEP, preview_float, refined
from preview_test import footprint, slabs
from rescue import FINE, SIDE
from rim_context import extend, load, neighbourhood
from source import Remote
from traces import Ranges
from verify import evidence


def planning(source, model, a, b):
    ctx, risk = evidence(source, a, b)
    base = refined(FINE, ctx, risk)
    logits = neighbourhood(model, ctx)
    broad = extend(ctx, risk, base, logits, guard=False)
    guarded = extend(ctx, risk, base, logits)
    lo, hi = a // STEP + 1, (b + STEP - 1) // STEP - 1
    target = source.preview(False, lo, hi)
    donor = preview_float(FINE, source.preview(True, lo, hi))
    extra = footprint("context", broad)[1:-1] & ~footprint("refined", base)[1:-1]
    for i, y, x in zip(*np.where((donor - target > 10) & extra), strict=True):
        # Ignore the mixed end bins. Each remaining cell fits in one Zarr chunk.
        z = (i + lo) * STEP
        cy, cx = y * STEP, x * STEP
        box = np.s_[2 * i + 2 : 2 * i + 4, 2 * y : 2 * y + 2, 2 * x : 2 * x + 2]
        yield (
            (z, cy // SIDE, cx // SIDE),
            cy % SIDE,
            cx % SIDE,
            broad[box] > 0,
            guarded[box] > 0,
        )


def read(reader, key):
    z, y, x = key
    if z % STEP or min(key) < 0:
        raise ValueError("Expected an aligned preview cell")
    for raw in (False, True):
        layer = SIDE * SIDE * (1 + int(raw))
        url = FINE.url(raw) + f"/{z // SIDE}/{y}/{x}"
        data = reader.part(
            f"conflict-{int(raw)}-{z}-{y}-{x}",
            url,
            z % SIDE * layer,
            STEP * layer,
            not raw,
        )
        if data:
            a = np.frombuffer(data, dtype="<u2" if raw else "u1").reshape(
                STEP, SIDE, SIDE
            )
            yield FINE.window(a) if raw else a
        else:
            yield np.zeros((STEP, SIDE, SIDE), "u1")


def score(mask, truth, donor):
    active = mask
    for axis in range(3):
        active = active.repeat(STEP // 2, axis=axis)
    proposed = active & (donor > 0)
    correct = np.count_nonzero(proposed & (donor == truth))
    wrong = np.count_nonzero(proposed & (donor != truth))
    return np.array([int(active.any()), int(wrong > 0), correct, wrong])


def study(reader, model):
    with ThreadPoolExecutor(4) as pool:
        for a, b in slabs(FINE):
            sites = list(planning(reader.source, model, a, b))
            sites.sort(key=lambda row: row[0])
            groups = {k: list(v) for k, v in groupby(sites, key=lambda row: row[0])}
            results = np.zeros((2, 4), dtype=np.int64)
            for rows, pair in zip(
                groups.values(),
                pool.map(lambda k: tuple(read(reader, k)), groups),
                strict=True,
            ):
                for _, y, x, *choices in rows:
                    reference, donor = (v[:, y : y + STEP, x : x + STEP] for v in pair)
                    for out, mask in zip(results, choices, strict=True):
                        out += score(mask, reference, donor)
            for name, stats in zip(("unguarded", "context"), results, strict=True):
                yield [a, b, name, len(sites), *stats]


HEADER = "start stop mode flagged proposed conflicting correct wrong"

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cache", required=True, type=Path)
    cli.add_argument("--offline", action="store_true")
    args = cli.parse_args()
    reader = Ranges(Remote(FINE, args.cache, args.offline))
    save(args.output, HEADER, study(reader, load(args.model)))
