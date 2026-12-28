"""Surface evidence for existing segmentations. Input points use native XYZ."""

import numpy as np


def directions(rows):
    """Unit normals from three ordered rows, following the supplied orientation."""
    points = np.asarray(rows, dtype=float)
    if (
        points.ndim != 3
        or points.shape[0] != 3
        or points.shape[1] < 2
        or points.shape[2] != 3
    ):
        raise ValueError("Supply three VCPS rows in order")
    v = np.cross(np.gradient(points[1], axis=0), points[2] - points[0])
    scale = np.linalg.norm(v, axis=1, keepdims=True)
    if not np.isfinite(scale).all() or np.any(scale < 1.0e-10):
        raise ValueError("Degenerate surface tangent")
    return v / scale


def locations(xyz, vectors=(0, 0, 1)):
    xyz = np.asarray(xyz, float)
    vectors = np.broadcast_to(np.asarray(vectors, float), xyz.shape)
    if (
        xyz.ndim != 2
        or xyz.shape[1] != 3
        or not np.isfinite(xyz).all()
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1)
    ):
        raise ValueError("Use finite XYZ points and unit normals")
    p = xyz[:, None, :] + vectors[:, None, :] * np.arange(-4, 5)[None, :, None]
    return np.floor(p[:, :, ::-1] + 0.5).astype(np.int64)


def sample(reader, xyz, vectors=(0, 0, 1)):
    """Keep zero measurements separate from lack of 8 x 8 tile support."""
    p = locations(xyz, vectors)
    if (p < 0).any() or (p >= reader.shape).any():
        raise IndexError("Profile crosses the edge of the scan")
    coords = p.reshape(-1, 3)
    ct = np.empty(len(coords), "u1")
    support = np.empty_like(ct)
    valid = np.empty(len(coords), bool)
    blocks, ids = np.unique(coords // 128, axis=0, return_inverse=True)
    for i, key in enumerate(blocks):
        crop = reader.block(key)
        chunk = crop.after
        take = ids == i
        iz, iy, ix = (coords[take] % 128).T
        ct[take] = chunk[iz, iy, ix]
        support[take] = crop.labels[iz, iy, ix]
        pack = np.pad(
            chunk, [(0, 0), (0, -chunk.shape[1] % 8), (0, -chunk.shape[2] % 8)]
        )
        flags = pack.reshape(
            len(pack), pack.shape[1] // 8, 8, pack.shape[2] // 8, 8
        ).any((2, 4))
        valid[take] = flags[iz, iy // 8, ix // 8]
    return {
        "zyx": p,
        "ct": ct.reshape(p.shape[:2]),
        "support": support.reshape(p.shape[:2]),
        "active": valid.reshape(p.shape[:2]),
    }
