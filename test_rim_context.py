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

    def test_overlay_configuration(self):
        for mode, weights, scan in [
            ("refined", 1, FINE),
            ("context", None, FINE),
            ("context", 1, COARSE),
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
