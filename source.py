"""Read a single PHerc1667 acquisition from the public stores or local arrays."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from rescue import SIDE, download


class Arrays:
    """Local Zarr or NumPy arrays. Supply unmodified level 0 and level 5 pairs."""

    def __init__(self, scan, masked, original, mask_preview, raw_preview):
        self.scan = scan
        self.arrays = {
            (0, False): masked,
            (0, True): original,
            (5, False): mask_preview,
            (5, True): raw_preview,
        }
        self.shape = tuple(masked.shape)
        for (level, raw), arr in self.arrays.items():
            expected = tuple((n + (1 << level) - 1) >> level for n in self.shape)
            if (
                len(arr.shape) != 3
                or arr.shape[1:] != expected[1:]
                or arr.shape[0] < expected[0]
                or np.dtype(arr.dtype) != np.dtype("<u2" if raw else "u1")
            ):
                raise ValueError("Mismatched local volumes or preview layout")

    def tile(self, raw, coord):
        return np.asarray(
            self.arrays[0, raw][tuple(slice(k * SIDE, (k + 1) * SIDE) for k in coord)]
        )

    def preview(self, raw, begin, end):
        return np.asarray(self.arrays[5, raw][begin:end])


class Remote:
    """Read-only level 0 and 5 source with a private, replayable cache."""

    def __init__(self, scan, cache, offline=False):
        self.scan = scan
        self.folder = Path(cache) / scan.name
        self.offline = offline
        self._shapes = {}
        self.shape = self.dimensions(False, 0)

    def _fetch(self, raw, level, key):
        name = "original" if raw else "masked"
        path = self.folder / name / str(level) / key
        url = f"{self.scan.url(raw)[:-1]}{level}/{key}"
        sparse = path.with_name(path.name + ".missing")
        if path.exists():
            data = path.read_bytes()
        elif not raw and key != ".zarray" and sparse.is_file():
            return b""
        else:
            if self.offline:
                raise FileNotFoundError(f"Uncached input {url}")
            data = download(url)
            if data is None:
                if raw or key == ".zarray":
                    raise FileNotFoundError(url)
                # Sparse Zarr v2 stores omit fill-value chunks.
                sparse.parent.mkdir(parents=True, exist_ok=True)
                sparse.touch()
                return b""
            self._validate(raw, key, data)
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, delete=False) as f:
                temp = Path(f.name)
                f.write(data)
            try:
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
        self._validate(raw, key, data)
        return data

    @staticmethod
    def _validate(raw, key, data):
        if key == ".zarray":
            json.loads(data)
        elif len(data) != SIDE**3 * (2 if raw else 1):
            raise ValueError("Invalid chunk length")

    def dimensions(self, raw, level):
        if (raw, level) in self._shapes:
            return self._shapes[raw, level]
        meta = json.loads(self._fetch(raw, level, ".zarray"))
        required = {
            "chunks": [SIDE] * 3,
            "order": "C",
            "compressor": None,
            "filters": None,
            "zarr_format": 2,
            "dimension_separator": "/",
            "fill_value": 0,
            "dtype": "<u2" if raw else "|u1",
        }
        if any(meta.get(k) != v for k, v in required.items()):
            raise ValueError("Unexpected array layout")
        shape = tuple(meta["shape"])
        if len(shape) != 3 or min(shape) <= 0:
            raise ValueError("Invalid volume shape")
        if hasattr(self, "shape"):
            needed = tuple((n + (1 << level) - 1) >> level for n in self.shape)
            if shape[1:] != needed[1:] or shape[0] < needed[0]:
                raise ValueError("Mismatched original or preview")
        self._shapes[raw, level] = shape
        return shape

    def _block(self, raw, level, coord):
        shape = self.dimensions(raw, level)
        if any(k < 0 or k * SIDE >= n for k, n in zip(coord, shape, strict=True)):
            raise IndexError(coord)
        data = self._fetch(raw, level, "/".join(map(str, coord)))
        if not data:
            return np.zeros((SIDE,) * 3, "u1")
        return np.frombuffer(data, dtype="<u2" if raw else "u1").reshape((SIDE,) * 3)

    def tile(self, raw, coord):
        return self._block(raw, 0, coord)

    def preview(self, raw, begin, end):
        depth, ny, nx = self.dimensions(raw, 5)
        if not 0 <= begin < end <= depth:
            raise IndexError((begin, end))
        array = np.empty((end - begin, ny, nx), dtype="<u2" if raw else "u1")

        def place(coord):
            z, y, x = coord
            block = self._block(raw, 5, coord)
            i, j = max(0, begin - z * SIDE), min(SIDE, end - z * SIDE)
            part = array[
                z * SIDE + i - begin : z * SIDE + j - begin,
                y * SIDE : (y + 1) * SIDE,
                x * SIDE : (x + 1) * SIDE,
            ]
            part[:] = block[i:j, : part.shape[1], : part.shape[2]]

        with ThreadPoolExecutor(4) as pool:
            keys = (
                (z, y, x)
                for z in range(begin // SIDE, 1 + (end - 1) // SIDE)
                for y, x in np.ndindex((ny + SIDE - 1) // SIDE, (nx + SIDE - 1) // SIDE)
            )
            list(pool.map(place, keys))
        return array
