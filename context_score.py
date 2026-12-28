"""Replay the original panels or reserve new XY columns before reading native planes."""

import argparse
import csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from near_test import INTERVALS, shortlist
from preview_test import footprint, slabs
from rescue import FINE
from rim_context import load
from source import Remote
from traces import Ranges
from verify import surfaces

RESULTS = Path(__file__).parent / "results"
SMALL = ("96", "160", "240", "long", "repeat", "near")


def prior():
    for tag in (*SMALL, "native", "boundary"):
        with (RESULTS / f"edge-{tag}.csv").open() as f:
            for row in csv.DictReader(f):
                if row.get("scan", FINE.name[:14]) != FINE.name[:14]:
                    continue
                if row.get("mode", row.get("method", "refined")) != "refined":
                    continue
                yield tag, row


def reserve(source, model, exclude=()):
    used = {(int(r["y"]), int(r["x"])) for _, r in prior()}
    used.update((int(r["y"]), int(r["x"])) for _, r in exclude)
    for a, b in INTERVALS:
        fields = surfaces(source, a, b, model)
        added = (fields["context"] > 0) & (fields["refined"] == 0)
        for z, y, x, count in shortlist(added, a, b, used):
            yield [a, b, z, y, x, count]


def save(path, header, rows):
    with path.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def chosen(path):
    with path.open() as f:
        for row in csv.DictReader(f):
            yield "unseen", row


def compare(fields, record, pair):
    tag, z, y, x = record[2:]
    a, b = record[:2]
    label, donor = pair
    idx = (
        np.arange(z - 4, z + 5) // 16 - 2 * (a // 32),
        slice(y * 8, y * 8 + 8),
        slice(x * 8, x * 8 + 8),
    )

    def support(mode):
        return (fields[mode][idx] > 0).repeat(16, -2).repeat(16, -1)

    def score(mask):
        return [
            np.count_nonzero(mask & (label == donor) & (donor > 0)),
            np.count_nonzero(mask & (label != donor) & (donor > 0)),
        ]

    old, new = support("refined"), support("context")
    return [
        tag,
        a,
        b,
        z,
        y,
        x,
        np.count_nonzero(label),
        *score(old),
        *score(new),
        *score(new & ~old),
        *score(old & ~new),
    ]


def short_scores(reader, model, records):
    by_height = defaultdict(list)
    for name, r in records:
        if name in (*SMALL, "unseen"):
            a, b, z, y, x = [int(r[k]) for k in ("start", "stop", "center", "y", "x")]
            by_height[a, b].append((name, z, y, x))

    def read(site):
        _, z, y, x = site
        return reader.strip(False, z, y, x), FINE.window(reader.strip(True, z, y, x))

    with ThreadPoolExecutor(4) as pool:
        for (a, b), sites in by_height.items():
            fields = surfaces(reader.source, a, b, model)
            for record, pair in zip(sites, pool.map(read, sites), strict=True):
                yield compare(fields, (a, b, *record), pair)


def whole(source, model):
    for a, b in slabs(FINE):
        fields = surfaces(source, a, b, model)
        lo, hi = a // 32 + 1, (b + 31) // 32 - 1
        target = source.preview(False, lo, hi)
        from contour import preview_float

        raw = preview_float(FINE, source.preview(True, lo, hi))
        old = footprint("refined", fields["refined"])[1:-1]
        new = footprint("context", fields["context"])[1:-1]
        for label, keep in (
            ("refined", old),
            ("context", new),
            ("added", new & ~old),
            ("removed", old & ~new),
        ):
            yield [
                a,
                b,
                label,
                keep.sum(),
                (keep & (target == 0) & (raw > 0)).sum(),
                (keep & (raw - target > 10)).sum(),
            ]


HEADER = "panel start stop center y x reference old old_wrong new new_wrong gained gained_wrong dropped dropped_wrong"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["choose", "new", "prior", "preview"])
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.task == "new" and args.plan is None:
        parser.error("Supply the reserved locations with --plan")
    source = Remote(FINE, args.cache, args.offline)
    model = load(args.model)
    if args.task == "choose":
        earlier = chosen(args.plan) if args.plan is not None else ()
        save(
            args.output, "start stop center y x cells", reserve(source, model, earlier)
        )
    elif args.task == "preview":
        save(
            args.output,
            "start stop mode touched empty large_difference",
            whole(source, model),
        )
    else:
        records = chosen(args.plan) if args.task == "new" else prior()
        save(args.output, HEADER, short_scores(Ranges(source), model, records))


if __name__ == "__main__":
    main()
