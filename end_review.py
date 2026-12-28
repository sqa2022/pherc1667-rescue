"""Audit high-discrepancy cells and every retained end proposal at native scale."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from context_score import save
from contour import refined
from end_test import sites
from rescue import BANDS, FINE
from review_cells import read
from rim_context import ends, extend, load, neighbourhood, outside
from source import Remote
from traces import Ranges
from verify import evidence


def intervals():
    shifted = sorted({b for _, b, *_ in sites()})
    for b in shifted:
        yield "shifted", b - 384, b
    # Replay the other heights with both Z edges four planes before
    # a chunk boundary. Avoid real gaps and their surviving flanks.
    for b in range(636, 23200, 128):
        a = b - 384
        if b in shifted or any(
            a < hi + 64 and b > lo - 64
            for scan, lo, hi in BANDS.values()
            if scan == FINE
        ):
            continue
        yield "aligned", a, b


def score(selected, sl, ref, donor):
    active = selected.repeat(16, 0).repeat(16, 1).repeat(16, 2)
    positive = (donor[sl] > 0) & active[sl]
    same = ref[sl] == donor[sl]
    return np.array(
        [
            int(positive.any()),
            int((positive & ~same).any()),
            (positive & same).sum(),
            (positive & ~same).sum(),
        ]
    )


def group(mask, direction):
    tip = mask[::direction][:2]
    h, w = np.array(tip.shape[1:]) // 2
    return tip.reshape(2, h, 2, w, 2).transpose(1, 3, 0, 2, 4)


def audit(reader, model):
    src = reader.source
    totals = defaultdict(lambda: np.zeros(6, dtype="i8"))
    for panel, a, b in intervals():
        ctx, risk = evidence(src, a, b)
        scores = neighbourhood(model, ctx)
        support = extend(ctx, risk, refined(FINE, ctx, risk), scores)

        broad = ends(ctx, risk, scores, support, None) == 3
        outer = outside(src, a, b, include_short=True)
        guarded = ends(ctx, risk, scores, support, outer) == 3
        for direction, z in ((-1, b), (1, a)):
            if panel == "shifted" and direction == 1:
                continue
            k = z // 32
            truth = src.preview(False, k, k + 1)[0]
            alert = ctx.raw[1:-1][::direction][0] - truth > 10

            method = panel + ("_short" if direction == 1 else "_long")
            options = [(method, group(guarded, direction), False)]
            if panel == "shifted":
                options.append(("initial_alerts", group(broad, direction), True))
            cache = {}
            for name, field, only_alerts in options:
                present = field.any(axis=(2, 3, 4))
                if only_alerts:
                    present &= alert
                row = totals[name]
                row[0] += 1
                row[1] += present.sum()
                for y, x in zip(*np.where(present), strict=True):
                    key = (32 * k, y // 4, x // 4)
                    if key not in cache:
                        cache[key] = tuple(read(reader, key))
                    u, v = (y % 4) * 32, (x % 4) * 32
                    # Restore increasing Z, then restrict to the gap.
                    piece = field[y, x][::direction]
                    sl = slice(28, 32) if direction == 1 else slice(0, 28)
                    row[2:] += score(
                        piece,
                        sl,
                        *(vol[:, u : u + 32, v : v + 32] for vol in cache[key]),
                    )
    for key, value in sorted(totals.items()):
        yield (key, *value)


HEADER = "panel intervals cells touched conflicts correct wrong"

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--offline", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    source = Remote(FINE, a.cache, a.offline)
    save(a.output, HEADER, audit(Ranges(source), load(a.model)))
