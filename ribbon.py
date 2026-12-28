"""Read nine adjacent VCPS rows, export TIFXYZ and replay a registered strip."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tifffile
import zarr

from contour import STEP, sample, stride
from profiles import directions, locations
from rescue import BANDS
from source import Remote
from traces import TESTS, Ranges, gather
from verify import optional_model, surfaces


def geometry(rows, left, right):
    if not 0 <= left < right <= rows.shape[1] or len(rows) != 11:
        raise ValueError("Select columns of an eleven-row VCPS neighbourhood")
    normals = np.stack([directions(rows[j : j + 3])[left:right] for j in range(9)])
    xyz = rows[1:-1, left:right]
    c = xyz.reshape(-1, 3)
    coords = np.stack([locations(c), locations(c, normals.reshape(-1, 3))])
    return xyz, normals, coords.reshape(2, *xyz.shape[:2], 9, 3)


def write_grid(folder, xyz, segment, scan):
    folder.mkdir()
    for i, k in enumerate("xyz"):
        tifffile.imwrite(folder / f"{k}.tif", xyz[..., i].astype("f"), metadata=None)
    box = [xyz.min(axis=(0, 1)).tolist(), xyz.max(axis=(0, 1)).tolist()]
    metadata = {
        "uuid": folder.name,
        "format": "tifxyz",
        "type": "seg",
        "scale": [1.0, 1.0],
        "bbox": box,
        "volume": scan.name.split("-")[0],
        "source_segment": segment,
    }
    (folder / "meta.json").write_text(json.dumps(metadata, indent=2) + "\n")


def export(reader, segment, center, start, fields, left, right, out, control):
    rows = reader.rows(segment, center, 5)
    xyz, normals, q = geometry(rows, left, right)
    if (q < 0).any() or (q >= reader.source.shape).any():
        raise ValueError("Profile outside CT")
    raw, ref, active, known = gather(reader, q, center, radius=8)
    if not control and known.any():
        raise ValueError("Archive contains signal here")
    raw, ref, active, known = [
        x.reshape(q.shape[:-1]) for x in (raw, ref, active, known)
    ]
    depth = min(field.shape[0] * stride(mode) for mode, field in fields.items())
    z = q[..., 0] - (start // STEP) * STEP
    if z.min() < 0 or z.max() >= depth:
        raise ValueError("Sampling outside the band")
    out.mkdir(parents=True, exist_ok=False)
    write_grid(
        out / f"{segment}-{left}-{right}.tifxyz", xyz, segment, reader.source.scan
    )
    root = zarr.open_group(str(out / "profiles.zarr"), mode="w-", zarr_format=2)
    root.attrs.update(
        {
            "segment": segment,
            "columns": [left, right],
            "axis_order": ["axial", "normal"],
            "center": center,
            "voxel_um": reader.source.scan.microns,
            "condition": "intact" if control else "gap",
        }
    )
    root.create_array("xyz", data=xyz)
    root.create_array("normals", data=normals)
    root.create_array("zyx", data=q)
    distinct = (np.diff(q, axis=-2) != 0).any(-1).all(-1)
    for name, field in fields.items():
        allowed = sample(field, name, start, q)
        signal = np.where(allowed, raw, 0)
        supported = active.astype(bool) & (allowed > 0)
        group = root.create_group(name)
        group.create_array("ct", data=signal)
        group.create_array("support", data=allowed)
        group.create_array("active", data=supported)
        for i, axis in enumerate(["axial", "normal"]):
            full = supported[i].all(-1)
            wrong = (
                int(((signal[i] > 0) & (signal[i] != ref[i])).sum()) if control else ""
            )
            false = int((supported[i] & (known[i] == 0)).sum()) if control else ""
            yield [
                segment,
                center,
                left,
                right,
                axis,
                name,
                full.size,
                int(full.sum()),
                int((full & distinct[i]).sum()),
                wrong,
                false,
            ]


def run(reader, band, segment, spans, out, control=False, model=None):
    scan, a, b = BANDS[band]
    _, z, check, ids = next(t for t in TESTS if t[0] == band)
    if segment not in ids or reader.source.scan != scan:
        raise ValueError("Check segment and scan")
    height = check if control else z
    start = height - (b - a) // 2 if control else a
    fields = surfaces(reader.source, start, start + b - a, model)
    out.mkdir(exist_ok=False, parents=True)
    with (out / "score.csv").open("x", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            [
                "segment",
                "z",
                "left",
                "right",
                "axis",
                "mode",
                "requested",
                "complete",
                "distinct",
                "wrong_bytes",
                "false_support",
            ]
        )
        for lo, hi in spans:
            for r in export(
                reader,
                segment,
                height,
                start,
                fields,
                lo,
                hi,
                out / f"{lo}-{hi}",
                control,
            ):
                w.writerow(r)
                print(*r, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--band", choices=[t[0] for t in TESTS], default="3B")
    p.add_argument("--segment", default="20231122192640")
    p.add_argument(
        "--span", nargs=2, action="append", type=int, metavar=("FIRST", "STOP")
    )
    p.add_argument("--offline", action="store_true")
    p.add_argument("--control", action="store_true")
    p.add_argument("--context", type=Path)
    args = p.parse_args()
    source = Remote(BANDS[args.band][0], args.cache, args.offline)
    run(
        Ranges(source),
        args.band,
        args.segment,
        args.span or [(0, 192), (6178, 6370)],
        args.out,
        args.control,
        optional_model(args.context),
    )
