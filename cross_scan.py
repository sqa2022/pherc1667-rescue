"""Move 3-D traces between the two registered PHerc1667 surface grids."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

FINE_UM = 2.399
COARSE_UM = 7.91
REGISTRATIONS = ("20251217075048-2.399um-t2", "20231117161658-7.91um")


def unit(v):
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(length > 1e-8, length, np.nan)


def frame(grid):
    """The two grids share parameters. Both coordinates and normals use ZYX."""
    if grid.ndim != 3 or grid.shape[-1] != 3 or min(grid.shape[:2]) < 2:
        raise ValueError("Expected a rectangular grid of ZYX triples")
    good = np.isfinite(grid).all(-1) & (grid > 0).all(-1)
    pos = np.where(good[..., None], grid, np.nan)
    normal = unit(np.cross(*np.gradient(pos, axis=(0, 1))))
    return np.concatenate((pos, normal), axis=-1)


def interpolate(data, uv):
    """Bilinear position and normal, with the two in-plane derivatives."""
    upper = np.array(data.shape[:2]) - 1
    i, j = np.minimum(np.floor(uv).astype(int), upper - 1).T
    u, v = (uv - np.column_stack((i, j))).T[:, :, None]
    a, b, c, d = data[i, j], data[i + 1, j], data[i, j + 1], data[i + 1, j + 1]
    du, dv = b - a, c - a
    cross = d - c - du
    values = a + u * du + v * dv + u * v * cross
    return (
        values[:, :3],
        unit(values[:, 3:]),
        (du + v * cross)[:, :3],
        (dv + u * cross)[:, :3],
    )


def project(fine, coarse, points, tolerance=0.2):
    """Invert the high-resolution grid and transport signed depth in microns.

    Return NaNs for holes, degeneracy or an unresolved inverse. Never look at
    the old volume or use ink labels to choose a position.
    """
    if fine.shape != coarse.shape:
        raise ValueError("Registration grids must share knot indices")
    p = np.asarray(points, float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("Expected finite ZYX positions")
    src = frame(fine)
    knots = np.argwhere(np.isfinite(src).all(-1))
    if not len(knots):
        return np.full_like(p, np.nan)
    _, index = cKDTree(fine[tuple(knots.T)]).query(p)
    uv = knots[index].astype(float)
    high = np.array(src.shape[:2]) - 1
    for _ in range(8):
        pos, n, du, dv = interpolate(src, uv)
        # Solve for the two tangential components along the local normal.
        a, b = np.cross(dv, n), np.cross(n, du)
        det = np.sum(du * a, axis=1)
        delta = np.stack((a, b), axis=1) @ (p - pos)[..., None]
        step = delta[..., 0] / np.where(abs(det) > 1e-7, det, np.nan)[:, None]
        uv = np.clip(uv + np.clip(np.nan_to_num(step), -1, 1), 0, high)
    pos, normal, _, _ = interpolate(src, uv)
    depth = np.sum((p - pos) * normal, axis=1, keepdims=True)
    error = np.linalg.norm(p - pos - normal * depth, axis=1)
    dst, direction, _, _ = interpolate(frame(coarse), uv)
    target = dst + direction * depth * (FINE_UM / COARSE_UM)
    target[(error > tolerance) | (abs(depth[:, 0]) > 24)] = np.nan
    return target


def read_surface(folder, segment, registration, fetch=False):
    from PIL import Image

    if not segment or segment in (".", "..") or any(c in segment for c in "/\\:"):
        raise ValueError("Expected a segment name")
    if registration not in REGISTRATIONS:
        raise ValueError("Unexpected acquisition")
    stem = segment.split("-")[0]
    directory = Path(segment) / "mesh" / f"{stem}-on-{registration}.tifxyz"
    planes = []
    for c in "zyx":
        relative = directory / f"{c}.tif"
        path = Path(folder) / relative
        if fetch and not path.exists():
            from rescue import download

            root = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"
            blob = download(f"{root}/PHerc1667/segments/{relative.as_posix()}")
            if not blob:
                raise FileNotFoundError(relative)
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as stream:
                stream.write(blob)
        with Image.open(path) as image:
            planes.append(np.array(image, dtype=np.float32))
    return np.stack(planes, -1)


def unpack(table):
    column = table["points_zyx"].combine_chunks()
    points = column.values.values.to_numpy().reshape(-1, 3)
    return points, column.offsets.to_numpy()


def project_traces(fine_table, coarse_table, grids):
    """Use the public older traces only to audit the projection."""
    points, offsets = unpack(fine_table)
    actual, boundaries = unpack(coarse_table)
    measured = {
        name: actual[i:j]
        for name, i, j in zip(
            coarse_table["scribble_id"].to_pylist(), boundaries, boundaries[1:]
        )
    }
    trace = np.repeat(np.arange(len(fine_table)), np.diff(offsets))
    labels = np.array(fine_table["label"].to_pylist())
    if not np.isin(labels, ["ink", "no_ink"]).all():
        raise ValueError("Unknown label")
    segments, which = np.unique(fine_table["segment"].to_pylist(), return_inverse=True)
    mapped = np.full_like(points, np.nan)
    for n, segment in enumerate(segments):
        idx = which[trace] == n
        mapped[idx] = project(*grids(segment), points[idx])
    error = np.full(len(mapped), np.nan)
    checked = 0
    for name, start, end in zip(
        fine_table["scribble_id"].to_pylist(), offsets, offsets[1:]
    ):
        if name in measured:
            other = measured[name]
            if len(other) != end - start:
                raise ValueError(f"Trace length mismatch for {name}")
            error[start:end] = np.linalg.norm(mapped[start:end] - other, axis=1)
            checked += len(other)
    print("Reference points", checked, "mapped", np.isfinite(error).sum())
    if np.isfinite(error).any():
        print("Median/95th/max error in voxels", np.nanpercentile(error, [50, 95, 100]))
    gap = (mapped[:, 0] >= 4222) & (mapped[:, 0] < 4606)
    selected = np.unique(trace[gap])
    print(
        "Gap points",
        gap.sum(),
        "traces",
        len(selected),
        "ink",
        (labels[selected] == "ink").sum(),
    )
    return {
        "positions": mapped[gap],
        "trace": trace[gap],
        "ink": (labels[trace[gap]] == "ink"),
        "segment": which[trace[gap]],
        "point": np.flatnonzero(gap),
    }


if __name__ == "__main__":
    import argparse

    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fine", type=Path)
    parser.add_argument("coarse", type=Path)
    parser.add_argument("segments", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch missing TIFXYZ planes from the public bucket",
    )
    args = parser.parse_args()

    def load(name):
        return tuple(
            read_surface(args.segments, name, scan, args.fetch)
            for scan in REGISTRATIONS
        )

    data = project_traces(pq.read_table(args.fine), pq.read_table(args.coarse), load)
    with args.out.open("xb") as stream:
        np.savez_compressed(stream, **data)
