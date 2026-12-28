import unittest
from types import SimpleNamespace

import numpy as np

from boundary import counts
from contour import coherent, corners, refined, sample, taper
from learn import training_windows
from near_test import shortlist
from overlay import Overlay
from preview_test import footprint
from rescue import COARSE, FINE
from rim_test import FRESH, LONG
from test_overlay import Inputs
from verify import evaluate


class RefinedTest(unittest.TestCase):
    def setUp(self):
        core = np.ones((3, 3))
        self.ctx = SimpleNamespace(core=core, before=core, after=core + 10)
        self.risk = np.full((3, 3, 3), -4.0)

    def test_corner_neighbor_only_blocks_incident_octant(self):
        for offset in np.ndindex(2, 2, 2):
            risk = self.risk.copy()
            risk[tuple(2 * i for i in offset)] = -2.5
            expected = np.full((2, 2, 2), 2)
            expected[offset] = 0
            np.testing.assert_array_equal(
                refined(COARSE, self.ctx, risk)[2:4, 2:4, 2:4], expected
            )
            risk[tuple(2 * i for i in offset)] = -2.0
            self.assertFalse(refined(COARSE, self.ctx, risk)[2:4, 2:4, 2:4].any())

    def test_fine_scan_and_retained_labels(self):
        self.assertTrue((refined(FINE, self.ctx, self.risk) == 2).all())
        self.ctx.after = self.ctx.before + 8
        self.assertFalse(refined(FINE, self.ctx, self.risk).any())
        self.risk.fill(-5.1)
        self.assertTrue((refined(FINE, self.ctx, self.risk) == 2).all())
        self.ctx.core[1, 1] = 21
        base = coherent(FINE, self.ctx, self.risk)
        original = base.copy()
        fine = corners(FINE, self.ctx, self.risk, base)
        self.assertTrue((fine[:, 2:4, 2:4] == 1).all())
        np.testing.assert_array_equal(original, base)

    def test_long_slab_center_and_symmetry(self):
        support = np.full((34, 6, 6), 2, "u1")
        support[:, 0, 0] = 1
        core = np.full((3, 3), 8.0)
        core[2, 2] = 9
        fine = taper(FINE, core, support)
        self.assertTrue((fine[:, 0, 0] == 1).all())
        self.assertTrue((fine[:, -1, -1] == 2).all())
        self.assertTrue((fine[16:18, 1, 1] == 0).all())
        np.testing.assert_array_equal(fine[:16], support[:16])
        np.testing.assert_array_equal(fine, fine[::-1])
        np.testing.assert_array_equal(taper(COARSE, core, support), support)
        self.assertTrue((support > 0).all())

    def test_local_evidence_only_in_the_first_five_layers(self):
        self.ctx.after = self.ctx.before
        risk = np.full((13, 3, 3), -4.0)
        risk[:, 1, 1] = -6.5
        old = corners(FINE, self.ctx, risk, near=False)
        new = corners(FINE, self.ctx, risk)
        self.assertFalse(old.any())
        self.assertTrue((new[:10, 2:4, 2:4] == 2).all())
        self.assertFalse(new[10:-10].any())
        np.testing.assert_array_equal(new, new[::-1])

    def test_native_coordinates_across_unaligned_start_and_blocks(self):
        source = Inputs()
        reader = Overlay(source, "refined", bands=[(120, 135)])
        field = np.zeros((4, 10, 10), dtype="u1")
        field[1, 0, 1] = 2
        field[2, 8, 8] = 1
        reader.support[120, 135] = field
        pts = np.array(
            [
                [121, 2, 15],
                [121, 2, 16],
                [128, 141, 130],
                [129, 139, 130],
                [134, 128, 128],
            ]
        )
        np.testing.assert_array_equal(
            sample(field, "refined", 120, pts), [0, 2, 1, 1, 1]
        )
        patch = reader.points(pts)
        np.testing.assert_array_equal(patch.labels, [0, 2, 1, 0, 1])
        np.testing.assert_array_equal(
            np.where(patch.added, 0, patch.after), patch.before
        )

    def test_replay_counts_partial_cells(self):
        src = Inputs()
        src.masked[:] = 0
        src.masked[125:130, :16, 16:32] = COARSE.window(np.array([36000], dtype="u2"))[
            0
        ]
        field = np.zeros((4, 10, 10), "u1")
        field[1:3, 0, 1] = 2
        other = np.ones((2, 5, 5), "u1")
        count = 5 * 16 * 16
        result = list(
            evaluate(src, 120, 125, 130, 0, 0, {"refined": field, "core": other})
        )
        self.assertEqual(
            result,
            [
                ("refined", count, count, 0, 0),
                ("core", count, count, 5 * 128 * 128 - count, 0),
            ],
        )

    def test_new_sites_use_highest_gain_and_never_reuse_columns(self):
        changes = np.zeros((12, 16, 16), bool)
        changes[2, :, :] = True
        changes[5, :9, :9] = True
        changes[2, 0, 0] = False
        used = {(1, 0)}
        self.assertEqual(
            list(shortlist(changes, 0, 192, used)),
            [(88, 0, 0, 64), (40, 0, 1, 64), (40, 1, 1, 64)],
        )
        self.assertEqual(list(shortlist(changes, 0, 192, used)), [])

    def test_column_hits_and_false_support(self):
        truth = np.zeros((32, 128, 128), dtype="u1")
        truth[12:21, 0, 0] = 25
        values = truth.copy()
        values[12:21, 0, 8] = 2
        self.assertEqual(counts(values, truth), [9, 9, 9, 64, 64])
        values[12, 1, 0] = 19
        self.assertEqual(counts(values, truth), [9, 10, 9, 63, 64])

    def test_conflicts_count_each_parent_once(self):
        field = np.zeros((4, 6, 8), "u1")
        field[0, 2, 3] = 1
        field[1, 3, 2] = 2
        active = footprint("refined", field)
        self.assertEqual(active.shape, (2, 3, 4))
        self.assertEqual(active.sum(), 1)
        self.assertTrue(active[0, 1, 1])

    def test_new_slabs_exclude_fitting_windows(self):
        for scan, intervals in (*FRESH.items(), *LONG.items()):
            for a, b in intervals:
                for i, j in training_windows(scan):
                    self.assertTrue(j < a // 32 - 1 or i - 1 > (b + 31) // 32)
