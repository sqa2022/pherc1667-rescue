import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import zarr

from rescue import COARSE, FINE, MARGIN, SIDE, Archive, recover, save


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.raw = np.full((2 * MARGIN + 3, 5, 8), 30000, dtype="<u2")
        self.masked = COARSE.window(self.raw)
        self.masked[MARGIN:-MARGIN] = 0

    def test_window_boundaries(self):
        for scan, first in [(COARSE, 12426), (FINE, 12652)]:
            values = np.array(
                [0, scan.low, first - 1, first, scan.high - 1, scan.high, 65535],
                dtype="<u2",
            )
            np.testing.assert_array_equal(
                scan.window(values), [0, 0, 0, 1, 254, 255, 255]
            )

    def test_restore_only_gap_without_mutating_input(self):
        self.raw[MARGIN, 0, 0] = 0
        self.raw[MARGIN + 1, 2, 3] = 60000
        copy = self.masked.copy()
        result = recover(COARSE, self.masked, self.raw)
        np.testing.assert_array_equal(result, COARSE.window(self.raw))
        np.testing.assert_array_equal(copy, self.masked)

    def test_preserve_signal_and_reject_bad_registration(self):
        for plane in (0, MARGIN - 1, MARGIN, -MARGIN, -1):
            with self.subTest(z=plane):
                altered = self.masked.copy()
                altered[plane, 0, 0] += 1
                with self.assertRaises(ValueError):
                    recover(COARSE, altered, self.raw)

    def test_empty_source_plane_or_outside(self):
        self.raw[MARGIN + 1] = 0
        with self.assertRaisesRegex(ValueError, "interior"):
            recover(COARSE, self.masked, self.raw)

    @patch("rescue.download", return_value=None)
    def test_missing_chunk_policy(self, download):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Archive.__new__(Archive)
            archive.scan, archive.cache = FINE, Path(tmp)
            with self.assertRaises(FileNotFoundError):
                archive.get(True, "15/30/30")
            with self.assertRaises(FileNotFoundError):
                archive.get(False, "13/30/30")
            self.assertIsNone(archive.get(False, "15/30/30", allow_missing=True))
            download.return_value = b"short"
            with self.assertRaisesRegex(ValueError, "Truncated"):
                archive.get(False, "15/30/30", allow_missing=True)

    def test_partial_chunks_and_missing_interior(self):
        archive = Archive.__new__(Archive)
        archive.shapes = {False: [1000, 512, 512], True: [1100, 512, 512]}

        def get(raw, key, allow_missing):
            block = int(key.split("/")[0])
            self.assertEqual(allow_missing, block == 2 and not raw)
            if allow_missing:
                return None
            z = np.arange(SIDE, dtype="<u2") + block * SIDE
            values = z if raw else z.astype("u1")
            return np.broadcast_to(values[:, None, None], (SIDE,) * 3).tobytes()

        archive.get = get
        masked, source = archive.pair(254, 510, 1, 1)
        np.testing.assert_array_equal(source[:, 0, 0], np.arange(190, 574))
        self.assertFalse(masked[256 - 190 : 384 - 190].any())
        self.assertEqual(masked[-1, 0, 0], 573 % 256)
        with self.assertRaises(ValueError):
            archive.pair(254, 510, 4, 1)

    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "test.zarr"
            tile = np.zeros((256, SIDE, SIDE), np.uint8)
            save(out, tile, "3C", 30, 30)
            with self.assertRaises(FileExistsError):
                save(out, tile + 1, "3C", 30, 30)
            self.assertFalse(zarr.open_group(str(out), mode="r")["0"][:].any())


if __name__ == "__main__":
    unittest.main()
