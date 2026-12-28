import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from contour import Context
from overlay import Overlay
from rescue import BANDS, COARSE, FINE
from test_overlay import Inputs

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "Install CPU PyTorch for the optional rim model")
class ContextTest(unittest.TestCase):
    @staticmethod
    def flat(shape, **geometry):
        z, y, x = shape
        edge = np.full((y, x), 48, dtype="u1")
        return SimpleNamespace(
            left=edge, right=edge.copy(), raw=np.full((z + 2, y, x), 48.0), **geometry
        )

    def test_narrowing_outline_requires_intensity_agreement(self):
        from rim_context import extend

        shape = (17, 3, 3)
        ctx = self.flat(shape, core=np.full((3, 3), 5.5), before=11, after=5.5)
        risk = np.full(shape, -6.0)
        scores = np.full(shape, -3.6)
        base = np.zeros((34, 6, 6), "u1")
        cell = np.s_[17, 3, 3]
        self.assertEqual(extend(ctx, risk, base, scores, interior=False)[cell], 0)
        self.assertEqual(extend(ctx, risk, base, scores)[cell], 2)
        ctx.right[:] = 57
        self.assertEqual(extend(ctx, risk, base, scores)[cell], 0)
        ctx.right[:] = 48
        ctx.raw[9] = 39
        self.assertEqual(extend(ctx, risk, base, scores)[cell], 0)
        ctx.raw[9] = 48
        risk[7, 0, 0] = -3.5
        self.assertEqual(extend(ctx, risk, base, scores)[cell], 0)
        self.assertFalse(base.any())

    def test_no_fit_at_real_gaps_or_boundary_sites(self):
        from rim_context import BOUNDARY, intervals

        windows = list(intervals())
        self.assertEqual(len(windows), 97)
        gaps = [(a, b) for scan, a, b in BANDS.values() if scan == FINE]
        for l, h in windows:
            for a, b in [*BOUNDARY, *gaps]:
                self.assertTrue(l * 32 >= b + 64 or h * 32 <= a - 64)

    def test_temporal_reversal(self):
        from rim_context import inputs

        raw = np.arange(6 * 25, dtype="f").reshape(6, 5, 5)
        ctx = Context(np.zeros((5, 5)), np.full((5, 5), 20), raw)
        reverse = Context(ctx.right, ctx.left, raw[::-1])
        a = inputs(ctx, 1, reverse=True)
        np.testing.assert_array_equal(a, inputs(reverse, 4))
        self.assertEqual(a.shape, (16, 5, 5))

    def test_guard_and_deep_support(self):
        from rim_context import extend

        shape = (14, 3, 3)
        risk = np.full(shape, -5.0)
        scores = np.full(shape, -4.5)
        ctx = self.flat(
            shape,
            core=np.zeros(shape[1:]),
            before=np.zeros(shape[1:]),
            after=np.zeros(shape[1:]),
        )
        base = np.zeros((28, 6, 6), dtype="u1")
        base[:, 0:2, 0:2] = 1
        base[:, 2:4, 2:4] = 2
        extended = extend(ctx, risk, base, scores)
        self.assertEqual(extended[1, 5, 5], 2)
        self.assertEqual(extended[13, 5, 5], 0)
        scores[:] = -2
        withdrawn = extend(ctx, risk, base, scores)
        self.assertEqual(withdrawn[1, 0, 1], 1)
        self.assertEqual(withdrawn[1, 2, 3], 0)
        ctx.core[:] = 7
        scores[:] = -3.5
        self.assertEqual(extend(ctx, risk, base, scores)[13, 5, 5], 2)
        scores[0] = np.nan
        with self.assertRaises(ValueError):
            extend(ctx, risk, base, scores)

    def test_far_corner_disagreement_stops_an_expansion(self):
        from rim_context import extend

        ctx = self.flat((3, 3, 3), core=np.ones((3, 3)), before=1, after=1)
        risk = np.full((3, 3, 3), -5.0)
        scores = risk.copy()
        risk[-1, -1, -1] = scores[-1, -1, -1] = 1
        base = np.zeros((6, 6, 6), "u1")
        self.assertEqual(extend(ctx, risk, base, scores, guard=False)[2, 2, 2], 2)
        self.assertEqual(extend(ctx, risk, base, scores)[2, 2, 2], 0)
        base[2, 2, 2] = 1
        self.assertEqual(extend(ctx, risk, base, scores)[2, 2, 2], 1)

    def test_receding_mask_alone_cannot_justify_fill(self):
        from rim_context import extend

        shape = (1, 1, 1)
        ctx = self.flat(
            shape,
            core=np.zeros((1, 1)),
            before=np.full((1, 1), 11),
            after=np.full((1, 1), -1),
        )
        base = np.zeros((2, 2, 2), "u1")
        field = extend(ctx, np.full(shape, -3.2), base, np.full(shape, -3.3))
        self.assertFalse(field.any())

    def test_odd_shape_and_parameter_roundtrip(self):
        from rim_context import Net, load, neighbourhood

        rng = np.random.default_rng(1)
        masked = np.full((13, 17), 50, dtype="u1")
        ctx = Context(masked, masked, rng.normal(45, 7, (5, 13, 17)).astype("f"))
        model = Net().eval()
        with tempfile.TemporaryDirectory() as d:
            file = Path(d) / "model.npz"
            np.savez(file, **{k: v.numpy() for k, v in model.state_dict().items()})
            loaded = load(file)
        y = neighbourhood(loaded, ctx)
        self.assertEqual(y.shape, (3, 13, 17))
        np.testing.assert_allclose(y, neighbourhood(model, ctx), atol=1e-6)

    def test_octant_diagnostic_uses_zyx_and_compares_bytes(self):
        from review_cells import score

        truth = np.zeros((32, 32, 32), "u1")
        donor = truth.copy()
        keep = np.zeros((2, 2, 2), bool)
        keep[1, 0, 0] = True
        truth[16, 0, 0] = donor[16, 0, 0] = 55
        donor[16, 0, 1] = 2
        donor[0, 0, 16] = 3
        np.testing.assert_array_equal(score(keep, truth, donor), [1, 1, 1, 1])
        np.testing.assert_array_equal(score(~keep, truth, donor), [1, 1, 0, 1])

    def test_only_open_cells_at_the_wider_end_change(self):
        from rim_context import ends

        shape = (5, 2, 3)
        ctx = self.flat(shape, before=5, after=2)
        ctx.left[:] = 52
        risk = np.full(shape, -4.0)
        scores = np.full(shape, -2.0)
        support = np.zeros((10, 4, 6), "u1")
        support[0, 0, :2] = [1, 2]
        expected = support.copy()
        expected[:2][expected[:2] == 0] = 3
        result = ends(ctx, risk, scores, support, (4, 4))
        np.testing.assert_array_equal(ends(ctx, risk, scores, support, (5, 5)), support)
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(np.count_nonzero(support), 2)
        ctx.left[:] = 51
        np.testing.assert_array_equal(ends(ctx, risk, scores, support, (4, 4)), support)
        ctx.right[:] = 52
        ctx.before, ctx.after = ctx.after, ctx.before
        np.testing.assert_array_equal(
            ends(ctx, risk, scores, support[::-1], (4, 4)), expected[::-1]
        )

    def test_reject_uncertain_ends(self):
        from rim_context import ends

        shape = (4, 1, 6)
        ctx = self.flat(
            shape,
            before=np.array([[5, 5, 5, 5, 3, 5]]),
            after=np.array([[2, 2, 2, 1, 2, 2]]),
        )
        risk = np.full(shape, -4.0)
        scores = np.full(shape, -2.0)
        risk[2, 0, 0] = -3
        ctx.left[:] = 52
        scores[2, 0, 1] = -1
        ctx.raw[3, 0, 2] += 9
        ctx.right[0, 5] += 9
        base = np.zeros((8, 2, 12), "u1")
        self.assertFalse(ends(ctx, risk, scores, base, (4, 4)).any())
        self.assertFalse(ends(ctx, risk[:2], scores[:2], base[:4], (4, 4)).any())

    def test_end_overlay_clips_left_and_right_mixed_planes(self):
        reader = Overlay(Inputs(FINE), "ends", bands=[(124, 156)], model=1)
        reader.support[124, 156] = np.full((4, 10, 10), 3, dtype="u1")
        crop = reader.read(np.s_[123:157, 0:5, 0:5])
        self.assertFalse(crop.labels[[0, -1]].any())
        self.assertEqual(crop.labels[1, 0, 0], 3)
        self.assertEqual(crop.labels[-2, 0, 0], 3)
        np.testing.assert_array_equal(
            np.where(crop.labels == 3, 0, crop.after), crop.before
        )

    def test_outer_planes_do_not_touch_the_hidden_interval(self):
        from rim_context import outside

        calls = []

        def preview(raw, a, b):
            calls.append((raw, a, b))
            return np.full((1, 9, 9), 64, dtype="u1")

        source = SimpleNamespace(shape=(512, 9, 9), preview=preview)
        first, last = outside(source, 124, 252)
        self.assertIsNone(first)
        self.assertEqual(last[4, 4], 5)
        self.assertEqual(calls, [(False, 9, 10)])
        short, _ = outside(source, 124, 252, include_short=True)
        self.assertEqual(short[4, 4], 5)
        self.assertEqual(calls[1], (False, 1, 2))
        with self.assertRaises(ValueError):
            outside(source, 28, 252)

    def test_native_review_excludes_the_four_surviving_planes(self):
        from end_review import score

        ref = np.ones((32, 32, 32), "u1")
        raw = ref.copy()
        raw[28:] = 2
        mask = np.zeros((2, 2, 2), bool)
        mask[1, 0, 0] = True
        np.testing.assert_array_equal(
            score(mask, slice(0, 28), ref, raw), [1, 0, 12 * 256, 0]
        )
        np.testing.assert_array_equal(
            score(mask, slice(28, 32), ref, raw), [1, 1, 0, 4 * 256]
        )

    def test_overlay_configuration(self):
        for mode, weights, scan in [
            ("refined", 1, FINE),
            ("context", None, FINE),
            ("context", 1, COARSE),
            ("ends", None, FINE),
            ("ends", 1, COARSE),
        ]:
            with self.assertRaises(ValueError):
                Overlay(Inputs(scan), mode, model=weights)
        reader = Overlay(Inputs(FINE), "context", bands=[(120, 135)], model=1)
        reader.support[120, 135] = np.full((10, 10, 10), 2, dtype="u1")
        values = reader.read(np.s_[119:136, 0:5, 0:5])
        self.assertEqual(values.after[1, 0, 0], 99)
        self.assertEqual(values.labels[2, 0, 0], 2)
        np.testing.assert_array_equal(
            np.where(values.added, 0, values.after), values.before
        )
