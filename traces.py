"""Recreate the six paired, ordered PHerc1667 trace experiments.

Only three VCPS rows and nine native planes per touched block are needed.
Supply a fresh output path. Raw responses and the resulting arrays are private.
"""

import argparse
import csv
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import zarr

from contour import sample
from profiles import directions, locations
from rescue import BANDS, COARSE, FINE, SIDE
from source import Remote
from verify import optional_model, surfaces

# Trace identities and paired control heights follow Wierenga's native profile panel.
TESTS = [
    (
        "7A",
        4414,
        3902,
        ["20231210132040", "20240304141531", "20240304144031", "20240304161941"],
    ),
    ("3B", 2755, 3516, ["20231122192640"]),
    ("3C", 11196, 9660, ["20231111135340"]),
]
VCPS = "https://dl.ash2txt.org/full-scrolls/Scroll4/PHerc1667.volpkg/paths"
HEADER = [
    "segment",
    "z",
    "condition",
    "axis",
    "mode",
    "points",
    "complete",
    "center_ge64",
    "wrong_bytes",
    "false_support",
]


def fetch(url, offset, size, sparse=False):
    end = offset + size - 1
    req = Request(
        url, headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"}
    )
    for attempt in range(3):
        try:
            with urlopen(req, timeout=60) as f:
                if f.status != 206 or not f.headers.get("Content-Range", "").startswith(
                    f"bytes {offset}-{end}/"
                ):
                    raise ValueError("Server did not return the requested range")
                data = f.read(size + 1)
                if len(data) != size:
                    raise ValueError("Short range read")
                return data
        except HTTPError as exc:
            if sparse and exc.code == 404:
                return b""
            if exc.code < 500 or attempt == 2:
                raise
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(2**attempt)


class Ranges:
    def __init__(self, source):
        self.source = source
        self.folder = source.folder / "ranges"

    def part(self, key, url, offset, size, sparse=False):
        path = self.folder / key
        if path.is_file():
            data = path.read_bytes()
        else:
            if self.source.offline:
                raise FileNotFoundError(path)
            data = fetch(url, offset, size, sparse)
            path.parent.mkdir(exist_ok=True, parents=True)
            with TemporaryDirectory(dir=path.parent) as td:
                tmp = Path(td) / "range"
                tmp.write_bytes(data)
                tmp.replace(path)
        if len(data) != size and not (sparse and len(data) == 0):
            raise ValueError("Invalid cached range length")
        return data

    def rows(self, segment, z, radius=1):
        if not segment.isdigit() or len(segment) != 14 or not 1 <= radius <= 24:
            raise ValueError("Expected a segment ID and a radius from 1 to 24")
        url = f"{VCPS}/{segment}/pointset.vcps"
        head, sep, first = self.part(segment + "-header", url, 0, 512).partition(
            b"<>\n"
        )
        if not sep or len(first) < 24:
            raise ValueError("Unsupported VCPS header")
        params = dict(line.split(": ", 1) for line in head.decode().splitlines())
        n = int(params["width"])
        y = z - int(np.frombuffer(first, "<f8", 3)[2])
        if not radius <= y < int(params["height"]) - radius or not 2 <= n <= 14000:
            raise ValueError("Trace outside the expected surface")
        key = f"{segment}-{z}" if radius == 1 else f"{segment}-{z}-r{radius}"
        count = 2 * radius + 1
        raw = self.part(key, url, len(head) + 3 + (y - radius) * 24 * n, count * 24 * n)
        rows = np.frombuffer(raw, "<f8").reshape(count, n, 3)
        if (
            not np.isfinite(rows).all()
            or not (
                rows[:, :, 2] == np.arange(z - radius, z + radius + 1)[:, None]
            ).all()
        ):
            raise ValueError("Segment is on a different plane")
        return rows

    def strip(self, raw, z, y, x, radius=4):
        if (
            not 1 <= radius <= 32
            or not radius <= z % SIDE < SIDE - radius
            or min(z, y, x) < 0
        ):
            raise ValueError("Experiment requires a single chunk in depth")
        shape = self.source.dimensions(raw, 0)
        if z + radius >= shape[0] or y * SIDE >= shape[1] or x * SIDE >= shape[2]:
            raise IndexError((z, y, x))
        url = self.source.scan.url(raw) + f"/{z // SIDE}/{y}/{x}"
        stride = SIDE * SIDE * (2 if raw else 1)
        key = f"{int(raw)}-{z}-{y}-{x}"
        if radius != 4:
            key += f"-r{radius}"
        count = 2 * radius + 1
        data = self.part(
            key, url, (z % SIDE - radius) * stride, count * stride, not raw
        )
        if not data:
            return np.zeros((count, SIDE, SIDE), "u1")
        return np.frombuffer(data, "<u2" if raw else "u1").reshape(count, SIDE, SIDE)


def gather(reader, coords, z, radius=4):
    """Sample CT and aligned 8 x 8 occupancy without discarding dark points."""
    points = coords.reshape(-1, 3)
    keys, which = np.unique(points[:, 1:] // SIDE, axis=0, return_inverse=True)
    out = np.empty((4, len(points)), "u1")

    def visit(item):
        i, (y, x) = item
        use = np.flatnonzero(which == i)
        iz, iy, ix = points[use].T
        iz = iz - (z - radius)
        if (iz < 0).any() or (iz > 2 * radius).any():
            raise IndexError("Profile exceeds the requested slab")
        iy = iy % SIDE
        ix = ix % SIDE
        for j, raw in enumerate([True, False]):
            volume = reader.strip(raw, z, int(y), int(x), radius)
            if raw:
                volume = reader.source.scan.window(volume)
            out[j, use] = volume[iz, iy, ix]
            live = volume.reshape(2 * radius + 1, 16, 8, 16, 8).any(axis=(2, 4))
            out[j + 2, use] = live[iz, iy // 8, ix // 8]

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(visit, enumerate(keys)))
    return out.reshape(4, -1, 9)


def measure(reader, rows, fields, start, sim, segment, group=None, save_mode="refined"):
    center = rows[1]
    z = int(center[0, 2])
    length = len(center)
    coords = np.concatenate([locations(center), locations(center, directions(rows))])
    raw, ref, active, known = gather(reader, coords, z)
    if not sim and known.any():
        raise ValueError("The archive now contains signal at a real test site")
    if group is not None:
        if save_mode not in fields:
            raise ValueError("Missing support field")
        group.attrs["mode"] = save_mode
        group.create_array("xyz", data=center)
        group.create_array("vectors", data=directions(rows))
    for mode, field in fields.items():
        allowed = sample(field, mode, start, coords)
        ct = np.where(allowed, raw, 0).astype("u1")
        live = active.astype(bool) & (allowed > 0)
        for axis, sl in [("axial", slice(0, length)), ("normal", slice(length, None))]:
            signal = ct[sl]
            yes = live[sl]
            if group is not None and mode == save_mode:
                branch = group.create_group(axis)
                branch.create_array("ct", data=signal)
                branch.create_array("active", data=yes)
                branch.create_array("support", data=allowed[sl])
                branch.create_array("zyx", data=coords[sl])
            wrong = int(((signal != ref[sl]) & (signal > 0)).sum()) if sim else ""
            extra = int((yes & (known[sl] == 0)).sum()) if sim else ""
            yield (
                segment,
                z,
                "intact" if sim else "gap",
                axis,
                mode,
                length,
                int(yes.all(1).sum()),
                int((signal[:, 4] >= 64).sum()),
                wrong,
                extra,
            )


def study(readers, store=None, save_mode="refined", model=None):
    for band, z, control, segments in TESTS:
        scan, a, b = BANDS[band]
        reader = readers[scan]
        for sim, height in [(False, z), (True, control)]:
            start = height - (b - a) // 2 if sim else a
            fields = surfaces(reader.source, start, start + (b - a), model)
            mode = (
                "context"
                if save_mode == "refined" and "context" in fields
                else save_mode
            )
            for segment in segments:
                rows = reader.rows(segment, height)
                group = (
                    store.create_group(segment)
                    if store is not None and not sim
                    else None
                )
                if group is not None:
                    group.attrs.update(
                        {"band": band, "source": scan.name, "pitch_um": scan.microns}
                    )
                yield from measure(
                    reader, rows, fields, start, sim, segment, group, mode
                )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--context", type=Path)
    cli.add_argument(
        "--save-mode",
        choices=("coherent", "guarded", "wide", "core", "reach", "refined", "corners"),
        default="refined",
    )
    cli.add_argument(
        "--profiles",
        action="store_true",
        help="Also write ordered arrays from the gaps",
    )
    opts = cli.parse_args()
    readers = {s: Ranges(Remote(s, opts.cache, opts.offline)) for s in (COARSE, FINE)}
    opts.output.mkdir(parents=True, exist_ok=False)
    store = (
        zarr.open_group(str(opts.output / "profiles.zarr"), mode="w-", zarr_format=2)
        if opts.profiles
        else None
    )
    with (opts.output / "traces.csv").open("x", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(HEADER)
        for row in study(readers, store, opts.save_mode, optional_model(opts.context)):
            writer.writerow(row)
            print(*row, flush=True)


if __name__ == "__main__":
    main()
