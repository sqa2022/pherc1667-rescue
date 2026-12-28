"""Reproduce the five named examples and compare Zarr, NumPy and disk reads."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr

from crop import export
from overlay import Overlay
from rescue import BANDS, COARSE, FINE
from source import Remote
from virtual import open_zarr

# XY starts and digests from ckchmod/pherc1667-bands, results/examples.csv.
CASES = [
    [
        "7A",
        1664,
        1664,
        "989cf5b772a4e5cc55260c3ed5c9695825f244d882751775e8999fbe6541cb62",
        "fd36b22e3805134e79f3b391f60241e5a28585c5fbf57df3fa85ef50d4b78b82",
    ],
    [
        "3A",
        4736,
        3072,
        "cdedba3b5e584ddaa9414979685d322ab69d145ac376964b1be2ee47391150de",
        "6265b00a772d96e638020a403ed62a410f538a8a513ee79f818e82630e922718",
    ],
    [
        "3B",
        3968,
        3968,
        "5833d532882b4710dd2d60e19e616b4154d6820c3c7803c1b8e26ec62264c4dd",
        "e9bcc259972cffd4ceb155876c39593410947a018e05a74efdc62e46b50b1455",
    ],
    [
        "3C",
        3968,
        3968,
        "adcbe004b861a172fa8258005ea7e96b73d1ab6e76e2acbe1b5fcd780afeee79",
        "40dac06086cfd11c48335d015abb0bd2bc53a524a2a23957bea5ee4ee4baecef",
    ],
    [
        "3D",
        3968,
        3968,
        "491cecea5befc333ddcc4028e8446722fd9a997a291f635203c1393bcf1c2635",
        "fa708b8db353f84c304904b9763ea689fc83bfe346981ccfa6c83d56a7df423e",
    ],
]


def reproduce(sources, output, view):
    readers = {s.scan: Overlay(s) for s in sources}
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "bundle"
        folder.mkdir()
        report = []
        for name, y, x, first, second in CASES:
            scan, start, stop = BANDS[name]
            reader = readers[scan]
            box = np.s_[start - 64 : stop + 64, y : y + 128, x : x + 128]
            result = reader.read(box)
            hashes = [
                sha256(v.tobytes()).hexdigest() for v in (result.before, result.after)
            ]
            if hashes != [first, second]:
                raise ValueError(f"Data changed for {name}")
            path = folder / (name + ".zarr")
            counts = export(reader, box, path, view)
            for g, index in [
                (open_zarr(reader), box),
                (zarr.open_group(str(path), mode="r"), np.s_[:]),
            ]:
                restored = g["0"][index]
                mark = g["labels/added/0"][index]
                np.testing.assert_array_equal(restored, result.after)
                np.testing.assert_array_equal(mark, result.added)
                np.testing.assert_array_equal(
                    g["labels/support/0"][index], result.labels
                )
                np.testing.assert_array_equal(
                    np.where(mark, 0, restored), result.before
                )
            report.append([name, y, x, *counts, *hashes])
            print(name, sum(counts[1:]), flush=True)
        with (folder / "examples.csv").open("x", newline="") as f:
            csv.writer(f, lineterminator="\n").writerows(
                [
                    [
                        "band",
                        "y",
                        "x",
                        "unchanged",
                        "core",
                        "contour",
                        "review",
                        "before",
                        "after",
                    ],
                    *report,
                ]
            )
        if view:
            links = [
                f'<li><a href="{name}.zarr/index.html">{name} · {BANDS[name][0].microns} μm</a></li>'
                for name, *_ in CASES
            ]
            (folder / "index.html").write_text(
                '<!doctype html><meta charset="utf-8"><title>PHerc1667</title><h1>Five sections</h1><ol>'
                + "".join(links)
                + "</ol>",
                encoding="utf8",
            )
        folder.rename(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--view", action="store_true")
    args = cli.parse_args()
    reproduce(
        [Remote(scan, args.cache, args.offline) for scan in (COARSE, FINE)],
        args.output,
        args.view,
    )
