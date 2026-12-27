"""Read-through recovery of interior PHerc1667 level-0 tiles from EduceLab-Scrolls."""

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np

MASKED = "https://data.aws.ash2txt.org/samples/PHerc1667/volumes"
ORIGINAL = "https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/volumes_zarr"
SIDE = 128
MARGIN = 64


@dataclass(frozen=True)
class Scan:
    name: str
    microns: float
    low: int
    high: int

    def url(self, raw):
        if raw:
            return f"{ORIGINAL}/{self.name.split('-')[0]}.zarr/0"
        return f"{MASKED}/{self.name}-masked.zarr/0"

    def window(self, raw):
        """Saturate before subtraction. The product needs more than 16 bits."""
        width = self.high - self.low
        scaled = np.clip(raw.astype(np.int32) - self.low, 0, width)
        return (scaled * 255 // width).astype(np.uint8)


COARSE = Scan("20231117161658-7.910um-53keV", 7.91, 12240, 59440)
FINE = Scan("20231107190228-3.240um-88keV", 3.24, 12460, 61260)

# Absolute level-0 z slices, stop exclusive. These are not chunk boundaries.
BANDS = {
    "7A": (COARSE, 4222, 4606),
    "3A": (FINE, 1788, 2300),
    "3B": (FINE, 2428, 2812),
    "3C": (FINE, 11132, 11260),
    "3D": (FINE, 19324, 19580),
}


def download(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=60) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code < 500 or attempt == 2:
                raise
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(2**attempt)


class Archive:
    """Reader for these two public, uncompressed Zarr v2 pairs."""

    def __init__(self, scan, cache):
        self.scan = scan
        self.cache = Path(cache) / scan.name
        self.shapes = {}
        for raw, dtype in [(False, "|u1"), (True, "<u2")]:
            meta = json.loads(self.get(raw, ".zarray"))
            expected = {
                "zarr_format": 2,
                "order": "C",
                "dtype": dtype,
                "compressor": None,
                "filters": None,
                "chunks": [SIDE] * 3,
                "dimension_separator": "/",
                "fill_value": 0,
            }
            if any(meta.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Unexpected array layout at {scan.url(raw)}")
            self.shapes[raw] = meta["shape"]

    def get(self, raw, key, allow_missing=False):
        url = f"{self.scan.url(raw)}/{key}"
        path = self.cache / ("original" if raw else "masked") / key
        if path.is_file():
            data = path.read_bytes()
        else:
            data = download(url)
            if data is None:
                if allow_missing:
                    return None
                raise FileNotFoundError(url)
            if key == ".zarray":
                json.loads(data)
            elif len(data) != SIDE**3 * (2 if raw else 1):
                raise ValueError(f"Truncated or unexpected chunk at {url}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return data

    def pair(self, start, stop, cy, cx):
        """Fetch one XY chunk column including both sides of a suspected gap."""
        lo, hi = start - MARGIN, stop + MARGIN
        if min(lo, cy, cx) < 0 or start >= stop:
            raise ValueError("Invalid interval or chunk index")
        for z, y, x in self.shapes.values():
            if hi > z or (cy + 1) * SIDE > y or (cx + 1) * SIDE > x:
                raise ValueError("Need a complete interior tile in both arrays")
        masked = np.zeros((hi - lo, SIDE, SIDE), np.uint8)
        source = np.empty_like(masked, dtype="<u2")
        for block in range(lo // SIDE, (hi - 1) // SIDE + 1):
            z = block * SIDE
            begin, end = max(z, lo), min(z + SIDE, hi)
            key = f"{block}/{cy}/{cx}"
            inside = start <= z and z + SIDE <= stop
            for raw, dest in [(False, masked), (True, source)]:
                data = self.get(raw, key, allow_missing=inside and not raw)
                if data is not None:
                    values = np.frombuffer(data, dest.dtype).reshape((SIDE,) * 3)
                    dest[begin - lo : end - lo] = values[begin - z : end - z]
        return masked, source


def recover(scan, masked, source):
    """Replace only a blank band bracketed by two exact 64-slice matches."""
    if masked.shape != source.shape or masked.ndim != 3 or len(masked) <= 2 * MARGIN:
        raise ValueError("Expected a matched pair with two margins")
    if masked.dtype != np.uint8 or source.dtype != np.dtype("<u2"):
        raise TypeError("Expected uint8 masked and little-endian uint16 source")
    gap = slice(MARGIN, -MARGIN)
    if masked[gap].any():
        raise ValueError("Target band already contains signal")
    candidate = scan.window(source)
    for flank in [slice(None, MARGIN), slice(-MARGIN, None)]:
        if not np.array_equal(masked[flank], candidate[flank]):
            raise ValueError("Mismatch outside the gap; check registration and masking")
    # Most pixels of every slice must have signal. Do not extrapolate a mask at the rim.
    if np.any(
        np.count_nonzero(candidate, axis=(1, 2)) < 0.8 * np.prod(masked.shape[1:])
    ):
        raise ValueError("Insufficient interior coverage")
    output = masked.copy()
    output[gap] = candidate[gap]
    return output


def save(path, array, band, cy, cx):
    """Write a standalone single-scale OME-Zarr crop with physical coordinates."""
    import zarr

    scan, start, stop = BANDS[band]
    origin = [start - MARGIN, cy * SIDE, cx * SIDE]
    group = zarr.open_group(str(path), mode="w-", zarr_format=2)
    group.create_array("0", data=array, chunks=(SIDE,) * 3)
    group.attrs["multiscales"] = [
        {
            "version": "0.4",
            "name": f"PHerc1667-{band}",
            "axes": [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"],
            "datasets": [
                {
                    "path": "0",
                    "coordinateTransformations": [
                        {"type": "scale", "scale": [scan.microns] * 3},
                        {
                            "type": "translation",
                            "translation": [v * scan.microns for v in origin],
                        },
                    ],
                }
            ],
        }
    ]
    group.attrs["recovery"] = {
        "origin_zyx": origin,
        "source": scan.url(True),
        "target": scan.url(False),
        "source_z_half_open": [start, stop],
        "window": [scan.low, scan.high],
        "credit": "EduceLab-Scrolls, EduceLab / University of Kentucky",
        "license": "https://dl.ash2txt.org/LICENSE.txt",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("band", choices=BANDS)
    parser.add_argument("cy", type=int, help="level-0 Y chunk index")
    parser.add_argument("cx", type=int, help="level-0 X chunk index")
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    scan, start, stop = BANDS[args.band]
    archive = Archive(scan, args.cache)
    masked, source = archive.pair(start, stop, args.cy, args.cx)
    result = recover(scan, masked, source)
    save(args.output, result, args.band, args.cy, args.cx)
    print(
        f"{args.output}  z=[{start}, {stop})  {np.count_nonzero(result) - np.count_nonzero(masked):,} nonzero voxels recovered"
    )


if __name__ == "__main__":
    main()
