import unittest

import numpy as np

from cross_scan import COARSE_UM, FINE_UM, project
from stroke_test import comparison, four_views, paired_tiles, restrict, score_tile


class Registration(unittest.TestCase):
    def setUp(self):
        a, b = np.mgrid[:9, :10]
        self.surface = np.stack(
            (a * 5 + 20, b * 4 + 10, np.full_like(a, 100)), axis=-1
        ).astype(float)

    def test_absolute_depth_preserved_under_rotated_registration(self):
        coarse = self.surface[:, :, [2, 0, 1]] + [10, 30, 50]
        p = np.array([[31.75, 28.5, 97], [41, 36.5, 101]])
        expected = [
            [110 - 3 * FINE_UM / COARSE_UM, 61.75, 78.5],
            [110 + FINE_UM / COARSE_UM, 71, 86.5],
        ]
        np.testing.assert_allclose(
            project(self.surface, coarse, p), expected, atol=1e-6
        )

    def test_no_interpolation_across_holes_or_far_from_sheet(self):
        coarse = self.surface.copy()
        coarse[4, 4] = -1
        out = project(
            self.surface,
            coarse,
            np.array([[39, 25, 100], [20, 14, 127], [15, 7, 100], [25, 14, 100]]),
        )
        self.assertTrue(np.isnan(out[:-1]).all())
        np.testing.assert_allclose(out[-1], [25, 14, 100])

    def test_reject_mismatched_grids_and_nonfinite_query(self):
        with self.assertRaises(ValueError):
            project(self.surface, self.surface[:-1], np.ones((1, 3)))
        with self.assertRaises(ValueError):
            project(self.surface, self.surface, np.array([[1, 2, np.nan]]))


class StrokeTest(unittest.TestCase):
    def test_rotation_about_voxel_center(self):
        vol = np.zeros((128, 128, 128), np.uint8)
        vol[14, 25, 113] = 197

        def lookup(cube, mask, query):
            idx = tuple(query.astype(int).T)
            self.assertTrue(mask[idx].all())
            return cube[idx]

        score = four_views(lookup)(vol, vol > 0, np.array([[14, 25, 113]]))
        np.testing.assert_array_equal(score, [197])

    def test_whole_pair_and_margin(self):
        p = np.array(
            [
                [4232, 8, 116],
                [4233, 12, 111],
                [4235, 7, 100],
                [4240, 15, 141],
                [4223, 20, 97],
                [np.nan, 20, 20],
            ]
        )
        ink = np.array([True, False, False, True, False, False])
        tiles = list(paired_tiles(p, ink))
        self.assertEqual(len(tiles), 1)
        self.assertEqual(tiles[0][0], (33, 0, 0))
        np.testing.assert_array_equal(tiles[0][1], [0, 1])

    def test_only_active_native_tiles_get_scores(self):
        x = np.zeros((128,) * 3, np.uint8)
        x[9, 8, 8] = 100
        points = np.array([[9, 15, 15], [9, 16, 15], [10, 9, 9]])

        def detect(cube, mask, q):
            self.assertEqual(q.shape, (1, 3))
            self.assertTrue(mask[9, 15, 15])
            return [1.5]

        np.testing.assert_equal(score_tile(x, points, detect), [1.5, np.nan, np.nan])

    def test_context_never_adds_query_sites(self):
        x = np.zeros((128,) * 3, np.uint8)
        x[9, 8, 8] = 100
        pts = np.array([[9, 15, 15], [9, 16, 15], [9, 9, 9]])
        preview = np.array([0.6, 0.9, np.nan])
        np.testing.assert_equal(restrict(preview, x, pts), [0.6, np.nan, np.nan])
        self.assertEqual(preview[1], 0.9)

    def test_missing_and_equal_scores_have_half_credit(self):
        ink = np.array([True, True, False, False])
        r = comparison(np.array([1, np.nan, 1, 0]), ink)
        self.assertEqual(
            (r["pairs"], r["scored"], r["wins"], r["losses"]), (4, 2, 1, 0)
        )
        self.assertEqual(r["concordance"], 0.625)
        self.assertEqual(comparison(np.full(4, np.nan), ink)["concordance"], 0.5)
        with self.assertRaises(ValueError):
            comparison(np.ones(4), np.ones(4, bool))


if __name__ == "__main__":
    unittest.main()
