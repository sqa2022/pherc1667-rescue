"""A read-only Zarr group backed by native chunks of an Overlay."""

import asyncio
import json
import re

import numpy as np
import zarr
from zarr.core.buffer import default_buffer_prototype
from zarr.storage import MemoryStore

from rescue import SIDE

CHANNELS = ("0", "labels/added/0", "labels/support/0")


def scales(scan, origin):
    steps = [scan.microns] * 3
    return [
        {
            "version": "0.4",
            "axes": [{"name": a, "type": "space", "unit": "micrometer"} for a in "zyx"],
            "datasets": [
                {
                    "path": "0",
                    "coordinateTransformations": [
                        {"type": "scale", "scale": steps},
                        {
                            "type": "translation",
                            "translation": [int(k) * scan.microns for k in origin],
                        },
                    ],
                }
            ],
        }
    ]


def metadata(reader, origin):
    return {
        "multiscales": scales(reader.scan, origin),
        "recovery": {
            "origin_zyx": list(origin),
            "original": reader.scan.url(True),
            "masked": reader.scan.url(False),
            "window": [reader.scan.low, reader.scan.high],
            "bands": reader.bands,
            "mode": reader.mode,
            "support": {
                "0": "unchanged",
                "1": "interior",
                "2": "contour",
                "3": "review",
            },
            "credit": "EduceLab-Scrolls, EduceLab / University of Kentucky",
            "license": "https://dl.ash2txt.org/LICENSE.txt",
        },
    }


def labels(scan, origin):
    return {
        "multiscales": scales(scan, origin),
        "image-label": {"version": "0.4", "source": {"image": "../../"}},
    }


def header(reader):
    group = {"zarr_format": 2}
    shape = reader.shape
    arr = {
        "zarr_format": 2,
        "shape": shape,
        "chunks": [SIDE] * 3,
        "compressor": None,
        "order": "C",
        "fill_value": 0,
        "filters": None,
        "dimension_separator": "/",
        "dtype": "|u1",
    }
    origin = (0, 0, 0)
    entries = {
        ".zgroup": group,
        ".zattrs": metadata(reader, origin),
        "labels/.zgroup": group,
        "labels/.zattrs": {"labels": ["added", "support"]},
    }
    for name in ("added", "support"):
        entries[f"labels/{name}/.zgroup"] = group
        entries[f"labels/{name}/.zattrs"] = labels(reader.scan, origin)
    for path in CHANNELS:
        entries[path + "/.zarray"] = arr
        entries[path + "/.zattrs"] = {}
    buffer = default_buffer_prototype().buffer
    return {k: buffer.from_bytes(json.dumps(v).encode()) for k, v in entries.items()}


class VirtualStore(MemoryStore):
    def __init__(self, reader):
        self.reader = reader
        super().__init__(store_dict=header(reader), read_only=True)

    def with_read_only(self, read_only=False):
        if not read_only:
            raise ValueError("A recovery overlay is read-only")
        return self

    def key_parts(self, key):
        match = re.fullmatch(r"(0|labels/(?:added|support)/0)/(\d+)/(\d+)/(\d+)", key)
        if not match:
            return None
        path, *indices = match.groups()
        coord = tuple(map(int, indices))
        if any(k * SIDE >= n for k, n in zip(coord, self.reader.shape)):
            return None
        return path, coord

    async def exists(self, key):
        return self.key_parts(key) is not None or await super().exists(key)

    async def get(self, key, prototype=None, byte_range=None):
        query = self.key_parts(key)
        if query is None:
            return await super().get(key, prototype, byte_range)
        path, coord = query
        part = await asyncio.to_thread(self.reader.block, coord)
        if path == "0":
            values = part.after
        elif path == "labels/added/0":
            values = part.added.astype("u1")
        else:
            values = part.labels
        if values.shape != (SIDE,) * 3:
            values = np.pad(values, [(0, SIDE - n) for n in values.shape])
        buffer = (prototype or default_buffer_prototype()).buffer.from_bytes(
            values.tobytes()
        )
        if byte_range is None:
            return buffer
        return await MemoryStore({key: buffer}, read_only=True).get(
            key, prototype, byte_range
        )


def open_zarr(reader):
    return zarr.open_group(store=VirtualStore(reader), mode="r", zarr_format=2)
