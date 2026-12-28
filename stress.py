"""Stress the support rule at preview scale. This includes training locations."""

import argparse
import csv
from pathlib import Path

from contour import Context, Forest, decide, preview_float
from learn import training_windows
from rescue import BANDS, COARSE, FINE
from source import Remote


def intervals(scan):
    lo, hi = (64, 320) if scan == COARSE else (32, 792)
    exclude = [(a // 32, (b + 31) // 32) for s, a, b in BANDS.values() if s == scan]
    for n in (4, 8, 12, 16):
        for a in range(lo, hi - n + 1, n):
            b = a + n
            if all(b < x or a > y for x, y in exclude):
                yield a, b


def score(src):
    sc = src.scan
    model = Path(__file__).parent / "models" / (sc.name.split("-")[0] + ".json")
    tree = Forest(model, sc)
    end = src.dimensions(False, 5)[0]
    mask = src.preview(False, 0, end)
    raw = src.preview(True, 0, end)
    fit = set(training_windows(sc))
    for a, b in intervals(sc):
        ctx = Context(mask[a - 1], mask[b], preview_float(sc, raw[a - 1 : b + 1]))
        rim = (ctx.core > 1) & (ctx.core <= (4 if sc == COARSE else 20))
        risk = tree.field(ctx, rim)[1:-1]
        truth = mask[a:b]
        for mode in ["core", "wide", "guarded"]:
            keep = decide(sc, ctx.core, risk, mode) > 0
            yield (
                sc.name[:14],
                a,
                b,
                int((a, b) in fit),
                mode,
                truth.size,
                (truth > 16).sum(),
                keep.sum(),
                (truth[keep] > 16).sum(),
                (truth[keep] == 0).sum(),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--offline", action="store_true")
    opts = p.parse_args()
    with opts.output.open("x", newline="") as out:
        w = csv.writer(out, lineterminator="\n")
        w.writerow(
            ["scan", "start", "stop", "fit_window", "mode", "cells", "over16", "selected", "covered", "over_zero"]
        )
        for scan in (COARSE, FINE):
            w.writerows(score(Remote(scan, opts.cache, opts.offline)))
