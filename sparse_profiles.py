"""Range-limited CT reader for the six registered midpoint rows."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import zarr

from contour import estimate, sample
from profiles import directions, locations
from rescue import BANDS, FINE, SIDE
from source import Remote
from traces import TESTS, Ranges
from verify import optional_model


class Meter(Ranges):
    """Account for unique logical range requests, including cache hits."""

    def part(self, key, url, offset, size, sparse=False):
        data = super().part(key, url, offset, size, sparse)
        self.source.requests[url, offset, size] = len(data)
        return data


class Sheets(Remote):
    """Read only the requested Z planes of level five, with separate cache keys."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.requests = {}

    def preview(self, raw, begin, end):
        depth, ny, nx = self.dimensions(raw, 5)
        if not 0 <= begin < end <= depth:
            raise IndexError((begin, end))
        reader = Meter(self)
        dtype = np.dtype("<u2" if raw else "u1")
        array = np.zeros((end - begin, ny, nx), dtype=dtype)

        def place(coord):
            z, y, x = coord
            lo, hi = max(z * SIDE, begin), min((z + 1) * SIDE, end)
            layer = SIDE * SIDE * dtype.itemsize
            url = self.scan.url(raw)[:-1] + f"5/{z}/{y}/{x}"
            key = f"plane-{int(raw)}-{lo}-{hi}-{y}-{x}"
            raw_part = reader.part(
                key, url, (lo % SIDE) * layer, (hi - lo) * layer, not raw
            )
            if raw_part:
                block = np.frombuffer(raw_part, dtype=dtype).reshape(
                    hi - lo, SIDE, SIDE
                )
                part = array[
                    lo - begin : hi - begin,
                    y * SIDE : (y + 1) * SIDE,
                    x * SIDE : (x + 1) * SIDE,
                ]
                part[:] = block[:, : part.shape[1], : part.shape[2]]

        keys = (
            (z, y, x)
            for z in range(begin // SIDE, (end - 1) // SIDE + 1)
            for y, x in np.ndindex((ny + SIDE - 1) // SIDE, (nx + SIDE - 1) // SIDE)
        )
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(place, keys))
        return array


# Eight consecutive rows of eight voxels. The range contains the row gaps.
WIDTH = 7 * SIDE + 8
OFFSETS = np.arange(8)[:, None] * SIDE + np.arange(8)


def runs(starts, limit):
    """Cut at the largest gaps, with at most limit requests per native chunk."""
    if limit not in (1, 2, 3, 4):
        raise ValueError("Expected one to four ranges")
    if not len(starts):
        return
    gaps = np.diff(starts) - WIDTH
    if np.any(gaps < -WIDTH):
        raise ValueError("Unsorted offsets")
    large = np.flatnonzero(gaps >= 4096)
    chosen = large[np.argsort(-gaps[large], kind="stable")[: limit - 1]]
    i = 0
    for j in [*sorted(chosen + 1), len(starts)]:
        yield slice(i, j), int(starts[i]), int(starts[j - 1]) + WIDTH
        i = j


def query(reader, z, cy, cx, points, limit, control=False):
    """Validate full masked planes, then read the aligned 8x8 donor supports."""
    iy, ix = points[:, 1:].T % SIDE
    iz = points[:, 0] - (z - 4)
    if (iz < 0).any() or (iz > 8).any():
        raise IndexError("Unexpected query depth")
    masked = reader.strip(False, z, cy, cx)
    if not control and masked[np.unique(iz)].any():
        raise ValueError("A masked plane is already populated")
    addr = (points[:, 0] % SIDE * SIDE + iy // 8 * 8) * SIDE + ix // 8 * 8
    starts, lookup = np.unique(addr, return_inverse=True)
    tiles = np.empty((len(starts), 8, 8), dtype="u1")
    url = reader.source.scan.url(True) + f"/{z // SIDE}/{cy}/{cx}"
    for take, lo, hi in runs(starts, limit):
        key = f"donor-{z // SIDE}-{cy}-{cx}-{lo}-{hi}"
        data = reader.part(key, url, lo * 2, (hi - lo) * 2)
        blocks = np.frombuffer(data, dtype="<u2")[
            starts[take, None, None] - lo + OFFSETS
        ]
        tiles[take] = reader.source.scan.window(blocks)
    return tiles[lookup, iy % 8, ix % 8], tiles.any((1, 2))[lookup]


def collect(reader, z, coords, support, limit=1, control=False):
    if coords.shape != support.shape + (3,) or coords.dtype.kind != "i":
        raise ValueError("Expected signed integer ZYX positions and matching support")
    if (coords < 0).any() or (coords >= reader.source.shape).any():
        raise IndexError("Coordinates outside acquisition")
    points = coords[support != 0]
    keys, which = np.unique(points[:, 1:] // SIDE, axis=0, return_inverse=True)
    ct = np.zeros(support.shape, dtype="u1")
    flags = np.zeros(support.shape, bool)
    index = np.flatnonzero(support)
    order = np.argsort(which)
    groups = np.split(order, np.bincount(which).cumsum()[:-1]) if len(keys) else []

    def fill(pair):
        (y, x), group = pair
        samples, live = query(reader, z, int(y), int(x), points[group], limit, control)
        ct.flat[index[group]] = samples
        flags.flat[index[group]] = live

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fill, zip(keys, groups, strict=True)))
    return ct, flags


def extract(reader, band, model, root=None, limit=1, control=False):
    scan, a, b = BANDS[band]
    _, z, check, ids = next(item for item in TESTS if item[0] == band)
    if reader.source.scan != scan:
        raise ValueError("Trace and scan differ")
    if control:
        z = check
        width = b - a
        a = z - width // 2
        b = a + width
    local = model if scan == FINE else None
    mode = "context" if local is not None else "refined"
    field = estimate(reader.source, a, b, mode, model=local)
    traces = []
    for segment in ids:
        rows = reader.rows(segment, z)
        normals = directions(rows)
        coords = np.stack([locations(rows[1]), locations(rows[1], normals)])
        traces.append((segment, rows[1], normals, coords))
    all_coords = np.concatenate([t[-1] for t in traces], axis=1)
    if (
        (all_coords < 0).any()
        or (all_coords >= reader.source.shape).any()
        or all_coords[..., 0].min() < a
        or all_coords[..., 0].max() >= b
    ):
        raise IndexError("Trace outside the requested slab")
    support = sample(field, mode, a, all_coords)
    ct, active = collect(reader, z, all_coords, support, limit, control)
    j = 0
    for segment, xyz, normals, coords in traces:
        group = None
        if root is not None:
            group = root.create_group(segment)
            group.attrs.update(
                {
                    "band": band,
                    "source": scan.name,
                    "pitch_um": scan.microns,
                    "mode": mode,
                }
            )
            group.create_array("xyz", data=xyz)
            group.create_array("vectors", data=normals)
        span = slice(j, j + len(xyz))
        for k, axis in enumerate(("axial", "normal")):
            arrays = {
                "ct": ct[k, span],
                "active": active[k, span],
                "support": support[k, span],
                "zyx": coords[k],
            }
            if group is not None:
                out = group.create_group(axis)
                for key, value in arrays.items():
                    out.create_array(key, data=value)
            yield segment, axis, arrays
        j += len(xyz)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--context", type=Path)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Read full native strips for an independent comparison",
    )
    parser.add_argument("--limit", type=int, choices=(1, 2, 3, 4), default=1)
    args = parser.parse_args()
    model = optional_model(args.context)
    args.output.mkdir(exist_ok=False, parents=True)
    root = zarr.open_group(str(args.output / "profiles.zarr"), mode="w-", zarr_format=2)
    with (args.output / "coverage.csv").open("x", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["segment", "axis", "requested", "complete"])
        for band, *_ in TESTS:
            reader = Meter(Sheets(BANDS[band][0], args.cache, args.offline))
            for segment, axis, arrays in extract(reader, band, model, root, args.limit):
                w.writerow(
                    [segment, axis, len(arrays["ct"]), arrays["active"].all(1).sum()]
                )
                if args.verify:
                    from traces import gather

                    xyz = arrays["zyx"]
                    raw, _, live, _ = gather(
                        Ranges(reader.source), xyz, int(xyz[0, 4, 0])
                    )
                    use = arrays["support"] > 0
                    if not np.array_equal(
                        arrays["ct"], np.where(use, raw, 0)
                    ) or not np.array_equal(arrays["active"], use & live.astype(bool)):
                        raise ValueError(f"Full-strip disagreement in {segment} {axis}")
            counts = reader.source.requests
            print(
                band,
                len(counts),
                "logical reads,",
                sum(counts.values()),
                "bytes (metadata and verification excluded)",
            )
