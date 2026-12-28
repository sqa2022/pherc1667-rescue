import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import tifffile
import zarr

from contour import coherent
from learn import training_windows
from rescue import COARSE, FINE
from ribbon import export, geometry
from rim_test import INTERVALS


class Reader:
    source = SimpleNamespace(scan=COARSE, shape=(128, 128, 128))

    def rows(self, segment, center, radius):
        z, x = np.mgrid[center - radius : center + radius + 1, 10:23]
        return np.stack((x, 15 + x**2 / 64, z), axis=-1)

    def strip(self, raw, z, y, x, radius):
        slab = np.zeros((2 * radius + 1, 128, 128), "u2" if raw else "u1")
        if raw:
            slab[:] = 30000
        return slab


class TestRibbon(unittest.TestCase):
    def test_registered_strip(self):
        r = Reader()
        rows = r.rows("test", 50, 5)
        xyz, n, q = geometry(rows, 2, 8)
        np.testing.assert_array_equal(xyz, rows[1:-1, 2:8])
        # At the cropped ends use the neighbours in the original, curved trace.
        np.testing.assert_allclose(n, geometry(rows, 0, 13)[1][:, 2:8])
        self.assertEqual(q.shape, (2, 9, 6, 9, 3))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "new"
            rows = list(
                export(
                    r,
                    "test",
                    50,
                    0,
                    {"coherent": np.ones((4, 4, 4), "u1")},
                    2,
                    8,
                    out,
                    False,
                )
            )
            self.assertEqual([r[6:8] for r in rows], [[54, 54], [54, 54]])
            group = zarr.open_group(str(out / "profiles.zarr"), mode="r")
            np.testing.assert_array_equal(group["zyx"][:], q)
            np.testing.assert_allclose(group["normals"][:], n)
            self.assertTrue(group["coherent/active"][:].all())
            for i, k in enumerate("xyz"):
                t = tifffile.imread(out / "test-2-8.tifxyz" / f"{k}.tif")
                np.testing.assert_array_equal(t, xyz[..., i].astype("f"))

    def test_bounds(self):
        rows = Reader().rows("", 50, 5)
        for lo, hi in [(-1, 6), (0, 14), (2, 2)]:
            with self.assertRaises(ValueError):
                geometry(rows, lo, hi)
        with self.assertRaises(ValueError):
            geometry(rows[1:], 0, 12)

    def test_rim(self):
        core = np.full((12, 12), 2.0)
        ctx = SimpleNamespace(core=core, before=core, after=core + 10)
        risk = np.full((5, 12, 12), -5.5)
        self.assertTrue((coherent(COARSE, ctx, risk) == 2).all())
        risk[1, 4, 4] = 1
        self.assertEqual(coherent(COARSE, ctx, risk)[1, 4, 5], 0)
        risk[:] = -4
        self.assertTrue((coherent(FINE, ctx, risk) == 2).all())
        ctx.after = core + 4
        self.assertTrue((coherent(FINE, ctx, risk) == 0).all())

    def test_exclude_training(self):
        for scan, pairs in INTERVALS.items():
            for a, b in pairs:
                for i, j in training_windows(scan):
                    self.assertTrue(j < a // 32 - 1 or i - 1 > (b + 31) // 32)
