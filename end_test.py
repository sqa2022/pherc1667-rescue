"""Score extra end cells on native controls and shifted nine-plane probes."""

import argparse
import csv
from itertools import groupby
from pathlib import Path

import numpy as np
import torch

from boundary import CASES
from context_score import RESULTS, save
from contour import refined
from rescue import BANDS, FINE
from rim_context import ends, extend, load, neighbourhood, outside
from source import Remote
from traces import Ranges
from verify import evaluate, evidence, plan, tile_mask


def estimate(source, model, a, b):
    ctx, risk = evidence(source, a, b)
    scores = neighbourhood(model, ctx)
    support = extend(ctx, risk, refined(FINE, ctx, risk), scores)
    labels = ends(ctx, risk, scores, support, outside(source, a, b))
    return ctx, labels == 3


def native(source, model):
    tests = [(a, b, "boundary", a, b, y, x) for a, b, y, x, *_ in CASES]
    tests.extend(
        (a, b, name, *where)
        for name, a, b, *where in plan(source, ["holdout32", "confirm48"])
    )
    for (a, b), group in groupby(sorted(tests), key=lambda r: r[:2]):
        _, field = estimate(source, model, a, b)
        for _, _, name, z0, z1, y, x in group:
            # Unchanged columns count as zero additional restorations.
            correct = wrong = 0
            if tile_mask(field, "ends", a, np.arange(z0, z1), y, x).any():
                _, _, correct, wrong, _ = next(
                    evaluate(source, a, z0, z1, y, x, {"ends": field})
                )
            yield name, a, b, z0, z1, y, x, correct, wrong


def sites():
    for tag in ("panels", "sites", "repeat"):
        with (RESULTS / f"context-{tag}.csv").open() as f:
            for j, r in enumerate(csv.DictReader(f)):
                z, y, x = [int(r[k]) for k in ("center", "y", "x")]
                b = z // 32 * 32 + 28
                a = b - 384
                if z >= b or any(
                    a < hi + 64 and b > lo - 64
                    for s, lo, hi in BANDS.values()
                    if s == FINE
                ):
                    continue
                yield a, b, tag, j, z, y, x


def shifted(source, model, read):
    """Leave the native probes fixed. Move the right edge over them."""
    for (a, b), group in groupby(sorted(sites()), key=lambda r: r[:2]):
        ctx, field = estimate(source, model, a, b)
        # This mixed bin was unavailable to the estimator. Four planes are
        # outside the test interval. Its mean only flags possible problems.
        k = b // 32
        truth = source.preview(False, k, k + 1)[0]
        delta = ctx.raw[-2] - truth
        cells = (
            field[-2:].reshape(2, len(truth), 2, truth.shape[1], 2).any(axis=(0, 2, 4))
        )
        yield "preview", b, -1, int(cells.sum()), int((delta[cells] > 10).sum()), 0, 0
        for _, _, tag, i, z, y, x in group:
            levels = np.arange(z - 4, z + 5)
            use = tile_mask(field, "ends", a, levels, y, x).repeat(16, 1).repeat(16, 2)
            use[levels >= b] = False
            good = wrong = 0
            if use.any():
                ref, donor = read(tag, i, z, y, x)
                use &= donor > 0
                good = np.count_nonzero(use & (donor == ref))
                wrong = np.count_nonzero(use & (donor != ref))
            yield tag, b, i, 0, 0, good, wrong


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["native", "shifted"])
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    src = Remote(FINE, args.cache, args.offline)
    net = load(args.model)
    if args.mode == "native":
        save(args.out, "study start stop z0 z1 y x correct wrong", native(src, net))
    else:
        reader = Ranges(src)

        def fetch(tag, i, z, y, x):
            return reader.strip(False, z, y, x), FINE.window(
                reader.strip(True, z, y, x)
            )

        save(
            args.out,
            "panel stop index cells alerts correct wrong",
            shifted(src, net, fetch),
        )
