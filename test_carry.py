import csv
import unittest

import numpy as np

from carry import HISTORY, carry
from carry_check import EDGE, PLAN, surface_grid
from carry_crop import START, Review, expand, masks
from rescue import FINE, SIDE


class Column:
    scan = FINE
    shape = (START + 300, SIDE, SIDE)

    def __init__(self):
        self.mask = np.zeros((SIDE + 2 * HISTORY, SIDE, SIDE), dtype="u1")
        self.mask[:HISTORY, :, :96] = 52
        self.mask[-HISTORY:, :, :64] = 52

    def tile(self, raw, coord):
        if raw:
            return np.full((SIDE,) * 3, 29000, dtype="u2")
        tile = np.zeros((SIDE,) * 3, dtype="u1")
        offset = coord[0] * SIDE - START + HISTORY
        first, last = max(0, offset), min(len(self.mask), offset + SIDE)
        tile[first - offset : last - offset] = self.mask[first:last]
        return tile


def proposal(blank, start, stop, ct):
    if blank[start:stop].any():
        raise AssertionError("Visible target")
    gate = np.zeros_like(ct, dtype=bool)
    gate[:, :, :32] = True
    return gate


class CarryTests(unittest.TestCase):
    def test_reversal_and_inclusion(self):
        column = Column()
        left, right = column.mask[:HISTORY], column.mask[-HISTORY:]
        ct = np.full((SIDE,) * 3, 44, dtype="u1")
        seed = np.zeros((16,) * 3, dtype=bool)
        seed[:, 0, 15] = True
        unchanged = seed.copy()
        out = carry(left, right, ct, seed)
        self.assertGreater(out.sum(), seed.sum())
        self.assertTrue(out[seed].all())
        np.testing.assert_array_equal(seed, unchanged)
        np.testing.assert_array_equal(
            out[::-1], carry(right[::-1], left[::-1], ct[::-1], seed[::-1])
        )
        np.testing.assert_array_equal(carry(left, left[::-1], ct, seed), seed)
        np.testing.assert_array_equal(carry(left, right * 0, ct, seed), seed)

    def test_hidden_reference_and_plane_protection(self):
        src = Column()
        before = masks(src, START, 0, 0, proposal)
        src.mask[HISTORY, 0, 0] = 51
        after = masks(src, START, 0, 0, proposal)
        for a, b in zip(before, after, strict=True):
            np.testing.assert_array_equal(a, b)
        reader = Review(src, 0, 0, proposal)
        _, crop = next(reader.blocks(reader.box))
        self.assertFalse(crop.labels[0].any())
        self.assertEqual(crop.after[0, 0, 0], 51)
        self.assertTrue((crop.labels == 3).any())
        np.testing.assert_array_equal(np.where(crop.added, 0, crop.after), crop.before)
        reader.mode = "scrolllab"
        _, base = next(reader.blocks(reader.box))
        np.testing.assert_array_equal(
            np.where(crop.labels == 3, 0, crop.after), base.after
        )

    def test_window_and_grid(self):
        for start, y, x in ((START + 1, 0, 0), (START, 1, 0), (START, 0, -1)):
            with self.assertRaises(ValueError):
                masks(Column(), start, y, x, proposal)

        def irregular(*args):
            candidate = proposal(*args)
            candidate[3, 3, 3] = False
            return candidate

        with self.assertRaisesRegex(ValueError, "inside a cell"):
            masks(Column(), START, 0, 0, irregular)
        grid = np.eye(16, dtype=bool)[None].repeat(16, axis=0)
        np.testing.assert_array_equal(expand(grid)[::8, ::8, ::8], grid)

    def test_mesh_rejects_stretched_and_outside_cells(self):
        i, j = np.indices((56, 13))
        plane = np.stack((16.0 * i, 16.0 * j, np.full_like(i, 30)), axis=-1)
        _, valid = surface_grid(plane, 6, [0, 0, 0])
        self.assertTrue(valid[0, 0])
        self.assertFalse(valid[160, 0])
        plane[..., 1] *= 2
        self.assertFalse(surface_grid(plane, 6, [0, 0, 0])[1].any())

    def test_panel_separation(self):
        with PLAN.open() as f:
            prior = [(int(r["start"]), int(r["stop"])) for r in csv.DictReader(f)]
        with EDGE.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 91)
        for group, n in (("transfer", 61), ("confirm", 30)):
            sites = [r for r in rows if r["panel"] == group]
            self.assertEqual(len({(r["start"], r["y"], r["x"]) for r in sites}), n)
            starts = {int(r["start"]) for r in sites}
            self.assertEqual(len(starts), 8)
            for start in starts:
                self.assertTrue(
                    all(start + SIDE + 56 <= a or start - 56 >= b for a, b in prior)
                )
                prior.append((start, start + SIDE))
