"""Rebuild the results and cross sections from the two public Zarr pairs."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import zarr
from PIL import Image, ImageDraw, ImageFont

from rescue import BANDS, COARSE, FINE, MARGIN, SIDE, Archive, recover, save

SITES = {
    "7A": [(13, 13), (10, 12), (16, 16)],
    "3A": [(30, 30)],
    "3B": [(30, 30)],
    "3C": [(30, 30), (35, 27)],
    "3D": [(30, 30)],
}
CONTROLS = [(COARSE, 5120, 5504, 12, 15), (FINE, 12800, 13312, 33, 34)]
GAP = slice(MARGIN, -MARGIN)


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def calibrate(source, masked):
    """Search around the linear fit to distinct, unsaturated intensity pairs."""
    raw, pos = np.unique(source, return_index=True)
    out = masked.ravel()[pos]
    use = (out > 0) & (out < 255)
    x, y = raw[use].astype(np.int32), out[use]
    slope, intercept = np.polyfit(x, y + 0.5, 1)
    lower, upper = round(-intercept / slope), round((255 - intercept) / slope)
    matches = [
        [lo, hi]
        for lo in range(lower - 4, lower + 5)
        for hi in range(upper - 4, upper + 5)
        if np.array_equal(255 * (x - lo) // (hi - lo), y)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected a unique window, found {matches}")
    return matches[0]


def control(archive, start, stop, cy, cx):
    truth, raw = archive.pair(start, stop, cy, cx)
    blank = truth.copy()
    blank[GAP] = 0
    repaired = recover(archive.scan, blank, raw)
    weights = np.arange(1, stop - start + 1)[:, None, None] / (stop - start + 1)
    ramp = (1 - weights) * truth[MARGIN - 1] + weights * truth[-MARGIN]
    baselines = {
        "blank": blank[GAP],
        "linear_z": np.rint(ramp).astype(np.uint8),
        "high_byte": raw[GAP] >> 8,
        "recovered": repaired[GAP],
    }
    metrics = {}
    for name, estimate in baselines.items():
        delta = np.abs(truth[GAP].astype(np.int32) - estimate)
        metrics[name] = {
            "wrong": int(np.count_nonzero(delta)),
            "mae": round(float(delta.mean()), 6),
        }
    np.testing.assert_array_equal(repaired, truth)
    return {
        "scan": archive.scan.name,
        "z": [start, stop],
        "tile": [cy, cx],
        "voxels": truth[GAP].size,
        "truth_sha256": digest(truth[GAP]),
        "errors": metrics,
    }


def check_crop(array, band, cy, cx):
    scan, start, _ = BANDS[band]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "tile.zarr"
        save(path, array, band, cy, cx)
        group = zarr.open_group(str(path), mode="r")
        np.testing.assert_array_equal(group["0"][:], array)
        expected = [start - MARGIN, cy * SIDE, cx * SIDE]
        assert group.attrs["recovery"]["origin_zyx"] == expected
        transforms = group.attrs["multiscales"][0]["datasets"][0][
            "coordinateTransformations"
        ]
        np.testing.assert_allclose(
            transforms[1]["translation"], np.multiply(expected, scan.microns)
        )


def experiment(archives):
    sections, rows, windows = [], [], {}
    for band, sites in SITES.items():
        scan, start, stop = BANDS[band]
        for cy, cx in sites:
            before, raw = archives[scan].pair(start, stop, cy, cx)
            if scan.name not in windows:
                window = calibrate(raw[:MARGIN], before[:MARGIN])
                np.testing.assert_array_equal(window, [scan.low, scan.high])
                windows[scan.name] = {
                    "band": band,
                    "tile": [cy, cx],
                    "first_64_z": [start - MARGIN, start],
                    "window": window,
                }
            after = recover(scan, before, raw)
            check_crop(after, band, cy, cx)
            blank = np.flatnonzero(~before.any(axis=(1, 2))) + start - MARGIN
            np.testing.assert_array_equal(blank, np.arange(start, stop))
            assert np.all(after.any(axis=(1, 2)))
            rows.append(
                {
                    "band": band,
                    "z": [start, stop],
                    "tile": [cy, cx],
                    "slices": len(blank),
                    "flank_voxels": 2 * MARGIN * SIDE**2,
                    "restored_nonzero": int(np.count_nonzero(after[GAP])),
                    "raw_sha256": digest(raw),
                    "masked_sha256": digest(before),
                    "output_sha256": digest(after),
                }
            )
            if (cy, cx) == sites[0]:
                sections.append(
                    (
                        band,
                        cy * SIDE + 64,
                        cx * SIDE,
                        before[:, 64, :].T,
                        after[:, 64, :].T,
                    )
                )
    controls = [control(archives[s], *args) for s, *args in CONTROLS]
    return {
        "calibration": windows,
        "interior_tiles": rows,
        "controls": controls,
    }, sections


def plot(sections, path):
    image = Image.new("RGB", (1376, 1100), "white")
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size):
        draw.text((x, y), text, fill="black", font=ImageFont.load_default(size=size))

    label(30, 16, "PHerc1667   /   Five missing bands at native resolution", 31)
    label(30, 63, "Published masked data", 22)
    label(704, 63, "Recovered from the 16-bit original", 22)
    for j, (name, y, x, before, after) in enumerate(sections):
        scan, start, stop = BANDS[name]
        top = 102 + j * 186
        label(
            30,
            top,
            f"{name}      {scan.microns} um      z = {start} to {stop - 1}      y = {y}      x = {x} to {x + SIDE - 1}",
            18,
        )
        for left, array in [(30, before), (704, after)]:
            image.paste(Image.fromarray(array), (left, top + 34))
            for edge in [MARGIN, array.shape[1] - MARGIN]:
                draw.line(
                    (left + edge, top + 25, left + edge, top + 33),
                    fill="black",
                    width=2,
                )
                draw.line(
                    (left + edge, top + 162, left + edge, top + 169),
                    fill="black",
                    width=2,
                )
    label(
        30,
        1034,
        "z increases to the right, x down. Ticks bound the gap. One pixel per voxel, identical 0-255 display range, 64 context slices per side.",
        17,
    )
    label(
        30,
        1062,
        "Source: EduceLab-Scrolls, EduceLab / University of Kentucky via Vesuvius Challenge. Data terms: https://dl.ash2txt.org/LICENSE.txt",
        16,
    )
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    archives = {s: Archive(s, args.cache) for s in (COARSE, FINE)}
    results, sections = experiment(archives)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "measurements.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    plot(sections, args.output / "sections.png")
    print(
        "Newly nonzero voxels:",
        sum(r["restored_nonzero"] for r in results["interior_tiles"]),
    )
    for row in results["controls"]:
        print(row["scan"], row["voxels"], row["errors"])


if __name__ == "__main__":
    main()
