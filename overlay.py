"""Lazy PHerc1667 repairs and aligned, reversible change labels."""

from collections import OrderedDict
from dataclasses import dataclass
from itertools import product
from threading import Lock

import numpy as np

import flank
from contour import STEP, estimate, stride
from rescue import BANDS, FINE, SIDE


@dataclass(frozen=True)
class Crop:
    before: np.ndarray
    after: np.ndarray
    labels: np.ndarray

    @property
    def added(self):
        return self.labels != 0


def bounds(box, shape):
    if (
        not isinstance(box, tuple)
        or len(box) != 3
        or any(not isinstance(s, slice) or s.step not in (1, None) for s in box)
    ):
        raise IndexError("Use three unit-stride Z, Y, X slices")
    start, stop, _ = zip(*(s.indices(n) for s, n in zip(box, shape)))
    if any(a >= b for a, b in zip(start, stop)):
        raise IndexError("Empty crop")
    return start, stop


def keys(start, stop):
    return product(
        *(range(a // SIDE, 1 + (b - 1) // SIDE) for a, b in zip(start, stop))
    )


def repair_plane_stack(masked, source, labels):
    """Protect each populated XY plane, regardless of the requested subregion."""
    if masked.shape != source.shape or source.shape != labels.shape:
        raise ValueError("Shape mismatch")
    usable = (~masked.any(axis=(1, 2)))[:, None, None] & (source > 0)
    flags = np.where(usable, labels, 0).astype("u1")
    return np.where(flags, source, masked), flags


class Overlay:
    """Read entire aligned native tiles before serving a sub-selection."""

    def __init__(self, source, mode="refined", bands=None, *, model=None):
        self.source = source
        self.shape = tuple(source.shape)
        self.scan = source.scan
        if mode not in (
            "guarded",
            "reach",
            "core",
            "wide",
            "coherent",
            "refined",
            "flank",
            "corners",
            "context",
            "ends",
        ):
            raise ValueError("Unknown support mode")
        if (mode in ("context", "ends")) != (model is not None):
            raise ValueError("Supply a model exactly when selecting context mode")
        if (model is not None or mode == "flank") and self.scan != FINE:
            raise ValueError("This mode is available on the fine scan only")
        self.model = model
        self.mode = mode
        if bands is None:
            bands = [(a, b) for scan, a, b in BANDS.values() if scan == self.scan]
        self.bands = sorted(bands)
        previous = 0
        for a, b in self.bands:
            if not previous <= a < b <= self.shape[0]:
                raise ValueError("Invalid or overlapping gaps")
            previous = b
        self.lock = Lock()
        self.tiles = OrderedDict()
        self.support = {}
        if mode == "flank":
            self._flank = flank.Review(source, self.bands)

    def block(self, coord):
        coord = tuple(map(int, coord))
        extent = tuple(
            min(SIDE, n - k * SIDE) for k, n in zip(coord, self.shape, strict=True)
        )
        if min(coord) < 0 or min(extent) <= 0:
            raise IndexError(coord)
        with self.lock:
            if coord not in self.tiles:
                self.tiles[coord] = self._block(coord, extent)
                if len(self.tiles) > 4:
                    self.tiles.popitem(last=False)
            self.tiles.move_to_end(coord)
            return self.tiles[coord]

    def _block(self, coord, extent):
        source = self.source
        z, y, x = (k * SIDE for k in coord)
        area = tuple(slice(d) for d in extent)
        masked = source.tile(False, coord)[area]
        if masked.shape != extent:
            raise ValueError("Incomplete masked block")
        out = masked.copy()
        flags = np.zeros(extent, "u1")
        donor = None
        for a, b in self.bands:
            low = max(a, z)
            high = min(b, z + extent[0])
            if low >= high:
                continue
            sub = slice(low - z, high - z)
            if masked[sub].any(axis=(1, 2)).all():
                continue
            base = "refined" if self.mode == "flank" else self.mode
            if (a, b) not in self.support:
                self.support[a, b] = estimate(source, a, b, base, model=self.model)
            step = stride(base)
            iz = np.arange(low, high) // step - (a // STEP) * (STEP // step)
            iy = (y + np.arange(extent[1])) // step
            ix = (x + np.arange(extent[2])) // step
            evidence = self.support[a, b][np.ix_(iz, iy, ix)]
            if self.mode == "flank" and not evidence.all():
                self._flank.extend(evidence, a, b, low, *coord[1:])
            if not evidence.any():
                continue
            if donor is None:
                donor = self.scan.window(source.tile(True, coord)[area])
            out[sub], flags[sub] = repair_plane_stack(masked[sub], donor[sub], evidence)
        for arr in (masked, out, flags):
            arr.setflags(write=False)
        return Crop(masked, out, flags)

    def blocks(self, box):
        start, stop = bounds(box, self.shape)
        for key in keys(start, stop):
            block = self.block(key)
            origin = tuple(k * SIDE for k in key)
            part = tuple(
                slice(max(0, a - o), min(SIDE, b - o))
                for a, b, o in zip(start, stop, origin)
            )
            dest = tuple(
                slice(o + s.start - a, o + s.stop - a)
                for o, s, a in zip(origin, part, start)
            )
            yield dest, Crop(block.before[part], block.after[part], block.labels[part])

    def read(self, box):
        start, stop = bounds(box, self.shape)
        shape = tuple(b - a for a, b in zip(start, stop))
        arrays = [np.empty(shape, "u1") for _ in range(3)]
        for dest, part in self.blocks(box):
            for arr, sub in zip(arrays, (part.before, part.after, part.labels)):
                arr[dest] = sub
        return Crop(*arrays)

    def points(self, zyx):
        """Query any integer array of points with last dimension (z,y,x)."""
        p = np.asarray(zyx)
        if p.shape[-1:] != (3,) or p.dtype.kind not in "iu":
            raise ValueError("Expected integer coordinates with shape (...,3)")
        if (p < 0).any() or (p >= self.shape).any():
            raise IndexError("Point outside the scan")
        q = p.reshape(-1, 3)
        unique, which = np.unique(q // SIDE, axis=0, return_inverse=True)
        values = np.empty((3, len(q)), "u1")
        for i, key in enumerate(unique):
            rows = np.flatnonzero(which == i)
            part = self.block(key)
            idx = tuple((q[rows] % SIDE).T)
            values[:, rows] = [
                arr[idx] for arr in (part.before, part.after, part.labels)
            ]
        return Crop(*(a.reshape(p.shape[:-1]) for a in values))
