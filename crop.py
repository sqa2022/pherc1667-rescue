"""Stream an OME-Zarr crop and optionally build a private, offline reader."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr

from flank import HALO, LOOKBACK
from overlay import Overlay, bounds
from rescue import BANDS, COARSE, FINE, SIDE
from source import Remote
from virtual import labels, metadata


def export(reader, box, path, view=False):
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    start, stop = bounds(box, reader.shape)
    shape = tuple(b - a for a, b in zip(start, stop))
    if view and np.prod(shape) > 16 * 1024**2:
        raise ValueError("Choose a crop of up to 16 Mi voxels for the offline reader")
    counts = np.zeros(4, dtype="i8")
    with TemporaryDirectory(dir=path.parent) as folder:
        stage = Path(folder) / "crop"
        root = zarr.open_group(str(stage), mode="w-", zarr_format=2)
        root.attrs.update(metadata(reader, start))
        marked = root.create_group("labels")
        marked.attrs["labels"] = ["added", "support"]
        options = {"shape": shape, "chunks": (SIDE,) * 3, "dtype": "u1"}
        ct = root.create_array("0", **options)
        outputs = []
        for name in ("added", "support"):
            group = marked.create_group(name)
            group.attrs.update(labels(reader.scan, start))
            outputs.append(group.create_array("0", **options))
        for dest, part in reader.blocks(box):
            ct[dest] = part.after
            outputs[0][dest] = part.added.astype("u1")
            outputs[1][dest] = part.labels
            counts += np.bincount(part.labels.ravel(), minlength=4)
        root.attrs["counts"] = counts.tolist()
        if view:
            from viewer import write_view

            write_view(stage / "index.html", ct[:], outputs[1][:], start, reader.scan)
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        stage.rename(path)
    return counts.tolist()


def estimate_size(scan, start, stop, *, ends=False, flanks=False):
    if any(a < 0 or a >= b for a, b in zip(start, stop, strict=True)):
        raise ValueError("Expected nonnegative, ordered bounds")
    # Two preview stores. Count all XY chunks once per touched z chunk.
    preview = set()
    extra = set()
    per_plane = 1 if scan == COARSE else 4
    for s, a, b in BANDS.values():
        if s != scan or max(start[0], a) >= min(stop[0], b):
            continue
        lo = a // 32 - 1
        hi = (b + 31) // 32
        for k in (lo - 1, lo, hi, hi + 1) if ends else (lo, hi):
            preview.add((1, k // SIDE))
        for k in range(lo // SIDE, 1 + hi // SIDE):
            preview.add((2, k))
        if flanks:
            for k in (*range(lo - LOOKBACK + 1, lo), *range(hi + 1, hi + LOOKBACK)):
                preview.add((1, k // SIDE))
            for first, last in [(a - HALO, a), (b, b + HALO)]:
                extra.update(range(first // SIDE, (last - 1) // SIDE + 1))
    nz, ny, nx = ((b - 1) // SIDE - a // SIDE + 1 for a, b in zip(start, stop))
    columns = ny * nx
    chunks = nz * columns
    extra.difference_update(range(start[0] // SIDE, (stop[0] - 1) // SIDE + 1))
    return {
        "voxels": int(np.prod(np.subtract(stop, start))),
        "native_tiles": chunks,
        "max_uncompressed_body_bytes": SIDE**3
        * (3 * chunks + len(extra) * columns + per_plane * sum(k for k, _ in preview)),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scan", choices=["791", "324"])
    cli.add_argument(
        "--box",
        type=int,
        nargs=6,
        metavar=("Z0", "Z1", "Y0", "Y1", "X0", "X1"),
        required=True,
    )
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--cache", type=Path, default=Path(".cache/overlay"))
    cli.add_argument(
        "--mode",
        choices=[
            "guarded",
            "reach",
            "core",
            "wide",
            "coherent",
            "refined",
            "corners",
            "flank",
        ],
        default="refined",
        help="Use flank on scan 324 to add reversible edge candidates",
    )
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--view", action="store_true")
    cli.add_argument(
        "--ends",
        action="store_true",
        help="Mark additional end candidates with support label 3",
    )
    cli.add_argument(
        "--context", type=Path, help="Path to a local rim_context fit for scan 324"
    )
    opts = cli.parse_args()
    if opts.mode == "flank" and opts.scan != "324":
        cli.error("Use --mode flank with scan 324")
    if opts.ends and not opts.context:
        cli.error("Use --ends with --context")
    if opts.context and (opts.scan != "324" or opts.mode != "refined"):
        cli.error("Use --context with 324 and the default rim mode")
    scan = COARSE if opts.scan == "791" else FINE
    start, stop = opts.box[::2], opts.box[1::2]
    print(
        json.dumps(
            estimate_size(
                scan, start, stop, ends=opts.ends, flanks=opts.mode == "flank"
            )
        )
    )
    if opts.dry_run:
        return
    source = Remote(scan, opts.cache, opts.offline)
    if any(b > n for b, n in zip(stop, source.shape)):
        cli.error("Requested box exceeds volume")
    if opts.context:
        from rim_context import load

        reader = Overlay(
            source, "ends" if opts.ends else "context", model=load(opts.context)
        )
    else:
        reader = Overlay(source, opts.mode)
    box = tuple(slice(a, b) for a, b in zip(start, stop))
    counts = export(reader, box, opts.output, opts.view)
    print(f"Added {sum(counts[1:]):,} voxels to {opts.output}")


if __name__ == "__main__":
    main()
