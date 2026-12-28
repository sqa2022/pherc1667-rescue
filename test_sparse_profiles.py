import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from rescue import FINE
from sparse_profiles import Meter, Sheets, collect, runs


class Blocks:
    def __init__(self):
        self.source = SimpleNamespace(shape=(128, 128, 128), scan=FINE)
        self.data = np.full(self.source.shape, 10000, dtype="<u2")
        self.mask = np.zeros((9, 128, 128), "u1")
        self.fetches = 0

    def strip(self, raw, z, y, x):
        return self.mask

    def part(self, key, url, offset, size):
        self.fetches += 1
        return self.data.view("u1").ravel()[offset : offset + size].tobytes()


class TestSparse(unittest.TestCase):
    def test_repeat_zero_measurement_and_missing_support(self):
        src = Blocks()
        src.data[11, 127, 127] = 65000
        p = np.array(
            [[11, 127, 127], [11, 127, 126], [11, 127, 127], [11, 127, 127], [11, 2, 3]]
        )
        s = np.array([1, 1, 0, 2, 1])
        for count in (1, 2, 4):
            ct, active = collect(src, 11, p, s, count)
            np.testing.assert_array_equal(ct, [255, 0, 0, 255, 0])
            np.testing.assert_array_equal(active, [1, 1, 0, 1, 0])
        src.mask[4, 0, 0] = 42
        with self.assertRaises(ValueError):
            collect(src, 11, p, s)
        with self.assertRaises(IndexError):
            collect(src, 11, p + 1, s)

    def test_no_support_skips_reads(self):
        src = Blocks()
        p = np.array([[11, 0, 0], [11, 1, 2]])
        ct, active = collect(src, 11, p, np.zeros(2))
        self.assertFalse(ct.any() or active.any() or src.fetches)

    def test_two_longest_skips(self):
        starts = np.array([200, 208, 7000, 8000, 25000, 50000])
        pieces = list(runs(starts, 3))
        self.assertEqual(
            [(lo, hi) for take, lo, hi in pieces],
            [(200, 8904), (25000, 25904), (50000, 50904)],
        )
        with self.assertRaises(ValueError):
            list(runs(starts, 0))
        with self.assertRaises(ValueError):
            list(runs(starts[::-1], 2))

    def test_cross_z_restart_partial_xy_and_missing_mask(self):
        src = Sheets.__new__(Sheets)
        src.scan = FINE
        src.dimensions = lambda r, l: (257, 129, 3)
        from pathlib import Path

        src.folder = Path(".")

        def part(self, key, url, offset, size, sparse=False):
            if sparse:
                return b""
            return np.full(size // 2, 1 + offset // 32768, dtype="<u2").tobytes()

        with patch.object(Meter, "part", part):
            raw = src.preview(True, 127, 130)
            self.assertEqual(raw.shape, (3, 129, 3))
            np.testing.assert_array_equal(raw[:, 128, 2], [128, 1, 1])
            self.assertFalse(src.preview(False, 127, 130).any())
            with self.assertRaises(IndexError):
                src.preview(False, 256, 258)
