import unittest

import numpy as np

import flank
from crop import estimate_size
from flank_check import Hidden, baselines
from flank_surface import sample
from overlay import Overlay
from rescue import COARSE, FINE
from test_overlay import Inputs


class Column:
    shape = (388, 128, 128)
    scan = FINE

    def __init__(self):
        self.masked = np.zeros(self.shape, dtype="u1")
        self.masked[:128, :, :48] = 41
        self.masked[256:, :, :96] = 41

    def tile(self, raw, coord):
        z = coord[0]
        view = self.masked[z * 128 : (z + 1) * 128]
        return np.full_like(view, 24000, dtype="u2") if raw else view

    def preview(self, raw, start, stop):
        if raw or (start < 8 and stop > 4):
            raise AssertionError("Unexpected preview read")
        return np.full((stop - start, 4, 4), 40, dtype="u1")


class FlankTest(unittest.TestCase):
    def setUp(self):
        self.src = Column()
        self.bands = [(128, 256)]

    def test_partial_mask_cells_and_motion(self):
        # With four visible slices at each end, the two cells are observed.
        origin, cells = flank.Review(self.src, self.bands).column(128, 256, 0, 0)
        self.assertEqual(origin, 124)
        self.assertEqual(cells.shape, (17, 16, 16))
        self.assertTrue(cells[0, :, :6].all())
        self.assertFalse(cells[0, :, 6:].any())
        self.assertFalse(cells[1, :, 7].any())
        self.assertTrue(cells[-2, :, 7].all())
        self.assertTrue(cells[-1, :, :12].all())
        self.assertFalse(cells[-1, :, 12:].any())

    def test_unavailable_or_overlapping_history(self):
        for a, b, other in [(4, 132, []), (256, 384, []), (128, 256, [(100, 110)])]:
            review = flank.Review(self.src, [(a, b)] + other)
            self.assertIsNone(review.column(a, b, 0, 0))
        with self.assertRaises(ValueError):
            Overlay(Inputs(COARSE), "flank")

    def test_history_stops_before_3c(self):
        ranges = flank.preview_ranges([(10880, 11008)], 10880, 11008, 26132)
        self.assertEqual(ranges, [(332, 340), (344, 347)])

    def test_brief_support_keeps_only_observed_end_cells(self):
        def brief(raw, start, stop):
            planes = np.zeros((stop - start, 4, 4), dtype="u1")
            planes[:2] = 40
            return planes

        self.src.preview = brief
        _, cells = flank.Review(self.src, self.bands).column(128, 256, 0, 0)
        self.assertTrue(cells[0].any())
        self.assertFalse(cells[1:-1].any())
        self.assertTrue(cells[-1].any())

    def test_no_bridge_from_only_one_visible_end(self):
        self.src.masked[124:128] = 0
        _, cells = flank.Review(self.src, self.bands).column(128, 256, 0, 0)
        self.assertFalse(cells[:-1].any())
        self.assertTrue(cells[-1].any())

    def test_padded_edge_tile(self):
        self.src.shape = (388, 128, 120)
        review = flank.Review(self.src, self.bands)
        self.assertIsNone(review.column(128, 256, 0, 0))

    def test_narrow_strip_needs_both_flanks_and_has_limited_reach(self):
        self.src.shape = (516, 128, 128)
        mask = np.zeros(self.src.shape, dtype="u1")
        mask[:128, :, 8:16] = 41
        mask[384:, :, 8:16] = 41
        self.src.masked = mask
        self.src.preview = lambda raw, i, j: np.full((j - i, 4, 4), 40, "u1")
        bands = [(128, 384)]
        _, cells = flank.Review(self.src, bands).column(128, 384, 0, 0)
        self.assertTrue(cells[1:9, :, 1].all())
        self.assertFalse(cells[9:-9].any())
        self.assertTrue(cells[-9:-1, :, 1].all())
        mask[388:396] = 0
        _, cells = flank.Review(self.src, bands).column(128, 384, 0, 0)
        self.assertFalse(cells[1:-1].any())

    def test_refined_and_visible_planes_are_unchanged(self):
        self.src.masked[170, 0, -1] = 41
        base = np.zeros((8, 8, 8), dtype="u1")
        base[:, :, :2] = 2
        old = Overlay(self.src, bands=self.bands)
        new = Overlay(self.src, "flank", self.bands)
        for reader in (old, new):
            reader.support[128, 256] = base
        expected = old.block((1, 0, 0))
        actual = new.block((1, 0, 0))
        extra = actual.labels == 3
        self.assertTrue(extra.any())
        self.assertFalse(extra[42].any())
        np.testing.assert_array_equal(np.where(extra, 0, actual.after), expected.after)
        np.testing.assert_array_equal(
            np.where(extra, 0, actual.labels), expected.labels
        )
        np.testing.assert_array_equal(
            np.where(actual.added, 0, actual.after), actual.before
        )

    def test_no_hidden_planes_on_either_input_path(self):
        self.src.masked[:] = 41
        hidden = Hidden(self.src, 124, 252)
        self.assertFalse(hidden.tile(False, (0, 0, 0))[124:].any())
        tile = hidden.tile(False, (1, 0, 0))
        self.assertFalse(tile[:124].any())
        self.assertTrue(tile[124:].all())
        self.assertTrue(self.src.masked.all())
        self.assertTrue(hidden.tile(True, (1, 0, 0)).all())
        with self.assertRaises(ValueError):
            hidden.preview(False, 3, 4)

    def test_comparator_requires_twelve_slices_on_each_side(self):
        self.src.masked[112:116] = 0
        self.src.masked[256:260] = 0
        self.src.masked[116, 0, 0] = 0
        self.src.masked[260, 0, 1] = 0
        direct, keep = baselines(self.src, 128, 256, 0, 0)
        self.assertTrue(direct.all())
        self.assertFalse(keep[0, :2].any())
        self.assertTrue(keep[0, 2:48].all())
        self.assertFalse(keep[:, 48:].any())

    def test_vertex_support_uses_only_corners_with_positive_weight(self):
        blocked = np.array([[False, False], [False, True]])
        points = np.array([[0.0, 0.5], [0.5, 0.5], [1.0, 1.0]])
        np.testing.assert_array_equal(sample(blocked, points), [0.0, 0.25, 1.0])

    def test_dry_run_counts_flanks_outside_crop(self):
        box = (11136, 3968, 7552), (11260, 4096, 7680)
        key = "max_uncompressed_body_bytes"
        extra = (
            estimate_size(FINE, *box, flanks=True)[key] - estimate_size(FINE, *box)[key]
        )
        self.assertEqual(extra, 2 * 128**3)


if __name__ == "__main__":
    unittest.main()
