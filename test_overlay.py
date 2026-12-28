import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import zarr

from contour import Context, Forest, decide, estimate, shared_core
from crop import export
from learn import training_windows
from overlay import Overlay
from profiles import directions, sample
from rescue import COARSE, FINE
from source import Arrays, Remote
from traces import measure
from virtual import open_zarr


class Inputs:
    def __init__(self, scan=COARSE):
        self.scan = scan
        self.shape = (160, 144, 131)
        self.masked = np.zeros(self.shape, "u1")
        self.masked[110, 0, 0] = 99
        self.masked[120, 0, 0] = 99
        self.masked[129, 139, 130] = 25
        self.calls = []

    def tile(self, raw, k):
        self.calls.append((raw, k))
        view = self.masked[tuple(slice(i * 128, (i + 1) * 128) for i in k)]
        return np.full(view.shape, 36000, "<u2") if raw else view


class TestOverlay(unittest.TestCase):
    def setUp(self):
        self.src = Inputs()
        self.reader = Overlay(self.src, bands=[(120, 135)])
        self.reader.support[120, 135] = np.full((4, 10, 10), 2, "u1")

    def test_partial_requested_plane_protected_by_signal_outside_roi(self):
        r = self.reader.read(np.s_[119:136, 117:143, 125:131])
        self.assertFalse(r.added[0].any())
        self.assertFalse(r.added[-1].any())
        self.assertFalse(r.added[1, :11, :3].any())
        self.assertTrue(r.added[1, 11:, 3:].all())
        self.assertEqual(r.after[10, 22, 5], 25)
        self.assertFalse(r.added[10, 11:, 3:].any())
        np.testing.assert_array_equal(np.where(r.added, 0, r.after), r.before)
        self.assertEqual(set(np.unique(r.labels)), {0, 2})
        self.assertEqual(self.src.masked.sum(), 223)

    def test_no_donor_outside_repair(self):
        self.reader.read(np.s_[139:143, 0:5, 0:10])
        # A full-block read includes a gap even if this selection does not.
        other = Overlay(self.src, bands=[])
        self.src.calls.clear()
        other.read(np.s_[100:103, :10, :4])
        self.assertEqual(self.src.calls, [(False, (0, 0, 0))])
        with self.assertRaises(ValueError):
            other.block((0, 0, 0)).after[0] = 0

    def test_bad_box_and_points(self):
        for index in (np.s_[0:0, :, :], np.s_[::2, :, :], np.s_[:, :]):
            with self.assertRaises(IndexError):
                self.reader.read(index)
        with self.assertRaises(IndexError):
            self.reader.points([[-1, 0, 1]])
        with self.assertRaises(ValueError):
            self.reader.points([[1.2, 3, 4]])
        with self.assertRaises(ValueError):
            Overlay(self.src, bands=[(100, 121), (120, 135)])

    def test_zarr_and_points(self):
        g = open_zarr(self.reader)
        with self.assertRaises(ValueError):
            g["0"][10, 0, 0] = 2
        q = np.array([[120, 5, 5], [125, 7, 7], [125, 7, 7], [129, 139, 130]])
        c = self.reader.points(q)
        for channel, expected in zip(
            ["0", "labels/added/0", "labels/support/0"], [c.after, c.added, c.labels]
        ):
            np.testing.assert_array_equal(g[channel].vindex[tuple(q.T)], expected)
        region = np.s_[115:151:2, 120:141:3, 120:131]
        np.testing.assert_array_equal(
            g["0"][region], self.reader.read(np.s_[:, :, :]).after[region]
        )

    def test_export_and_reapply(self):
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d) / "part.zarr"
            box = np.s_[118:138, 116:140, 108:131]
            tally = export(self.reader, box, dst, True)
            g = zarr.open_group(str(dst), mode="r")
            self.assertEqual(g.attrs["recovery"]["origin_zyx"], [118, 116, 108])
            self.assertEqual(sum(tally), 20 * 24 * 23)
            self.assertNotIn(
                "/*DATA*/null", (dst / "index.html").read_text(encoding="utf8")
            )
            np.testing.assert_array_equal(g["0"][:], self.reader.read(box).after)
            with self.assertRaises(FileExistsError):
                export(self.reader, box, dst)
            self.src.masked = self.reader.read(np.s_[:, :, :]).after
            fresh = Overlay(self.src, bands=[(120, 135)])
            self.assertFalse(fresh.read(box).added.any())

    def test_native_profile_and_sharp_edge(self):
        xyz = np.array([[1.0, 0.0, 121.0], [130.0, 139.0, 129.0]])
        values = sample(self.reader, xyz)
        self.assertTrue(values["active"][0, 3])
        self.assertEqual(values["ct"][0, 3], 0)
        np.testing.assert_array_equal(
            values["ct"], self.reader.points(values["zyx"]).after
        )
        with self.assertRaises(IndexError):
            sample(self.reader, np.array([[3, 1, 0.0]]))
        with self.assertRaises(ValueError):
            directions(np.zeros((3, 2, 3)))

    def test_missing_chunks(self):
        with tempfile.TemporaryDirectory() as folder:
            remote = Remote.__new__(Remote)
            remote.scan = COARSE
            remote.folder = Path(folder)
            remote.offline = False
            with patch("source.download", return_value=None):
                self.assertEqual(remote._fetch(False, 0, "1/2/3"), b"")
                with self.assertRaises(FileNotFoundError):
                    remote._fetch(True, 0, "1/2/3")
            remote.offline = True
            self.assertEqual(remote._fetch(False, 0, "1/2/3"), b"")
            with self.assertRaises(FileNotFoundError):
                remote._fetch(False, 0, "1/2/4")
            with self.assertRaises(ValueError):
                remote._validate(False, "1/2/4", b"x")

    def test_layout(self):
        s = self.src
        m = s.masked
        u = m.astype("<u2")
        five = np.s_[::32, ::32, ::32]
        source = Arrays(COARSE, m, u, m[five], u[five])
        self.assertEqual(source.tile(False, (1, 1, 1)).shape, (32, 16, 3))
        with self.assertRaises(ValueError):
            Arrays(COARSE, m, u, m[five], m[five])


class TestContour(unittest.TestCase):
    def test_no_masked_gap_information(self):
        for scan in [COARSE, FINE]:

            class Preview:
                def preview(self, raw, a, b):
                    if raw:
                        return np.full((b - a, 60, 60), 20000, dtype="u2")
                    if not (b <= 2 or a >= 6):
                        raise AssertionError("Looked inside gap")
                    return np.full((b - a, 60, 60), 52, dtype="u1")

            src = Preview()
            src.scan = scan
            mask = estimate(src, 65, 186, "guarded")
            self.assertEqual(mask.shape, (4, 60, 60))
            self.assertTrue((mask[:, 30, 30] == 1).all())
            self.assertFalse((mask[:, 0] == 1).any())
            full = estimate(src, 65, 186, "reach")
            np.testing.assert_array_equal(mask, np.where(full == 3, 0, full))
            new = estimate(src, 65, 186, "coherent")
            self.assertTrue((new[mask == 1] == 1).all())
            self.assertFalse((new == 3).any())

    def test_empty(self):
        empty = np.zeros((5, 5))
        self.assertFalse(shared_core(empty, empty).any())
        ctx = Context(empty, empty, np.zeros((3, 5, 5), "f"))
        path = Path(__file__).parent / "models" / "20231117161658.json"
        self.assertTrue(np.isinf(Forest(path, COARSE).field(ctx)).all())
        with self.assertRaises(ValueError):
            Forest(path, FINE)

    def test_disjoint(self):
        for scan, extra in [(COARSE, [3134, 7614]), (FINE, [10940, 12604])]:
            for start in extra:
                for a, b in training_windows(scan):
                    self.assertTrue(b * 32 <= start or a * 32 >= start + 128)

    def test_profiles_preserve_measured_zeros(self):
        class Reader:
            source = Inputs()

            def strip(self, raw, z, y, x, radius=4):
                slab = np.zeros((9, 128, 128), "u2" if raw else "u1")
                if raw:
                    slab[:, :, 4:] = 30000
                return slab

        rows = np.array([[[x, 10, z] for x in (1, 2, 3, 4, 5)] for z in (49, 50, 51)])
        fields = {"guarded": np.ones((3, 4, 4), "u1")}
        output = list(measure(Reader(), rows, fields, 0, False, "segment"))
        self.assertEqual(len(output), 2)
        self.assertEqual(output[0][6:8], (5, 2))
        self.assertEqual(output[0][-1], "")

    def test_review_does_not_change_guarded(self):
        for s in (COARSE, FINE):
            d = np.full((9, 10), 2.9)
            p = np.full((3, 9, 10), -3.0)
            np.testing.assert_array_equal(
                decide(s, d, p, "guarded"),
                np.where(decide(s, d, p, "reach") == 3, 0, decide(s, d, p, "reach")),
            )
