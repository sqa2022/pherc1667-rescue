"""Predict which parts of a blank slab belonged to the scroll mask.

Inputs are two intact flanks from the masked preview and the independent,
unmasked acquisition. One preview cell spans 32 samples on each axis.
"""

import json
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

STEP = 32


def preview_float(scan, source):
    return np.clip(
        (source.astype("f") - scan.low) * (255 / (scan.high - scan.low)), 0, 255
    )


def inside_distance(binary):
    # Keep the scan border outside, even when the scroll touches it.
    return nd.distance_transform_edt(np.pad(binary, 1))[1:-1, 1:-1].astype("f")


def signed_distance(binary):
    return inside_distance(binary) - nd.distance_transform_edt(~binary).astype("f")


def shared_core(left, right):
    regions, n = nd.label((left > 16) & (right > 16))
    if not n:
        return np.zeros_like(left, dtype="f")
    counts = np.bincount(regions.ravel())
    return inside_distance(regions == np.argmax(counts[1:]) + 1)


@dataclass
class Context:
    """Flanks at indices lo and hi, original preview including both endpoints."""

    left: np.ndarray
    right: np.ndarray
    raw: np.ndarray

    def __post_init__(self):
        if (
            self.left.shape != self.right.shape
            or self.left.ndim != 2
            or self.raw.ndim != 3
            or self.raw.shape[1:] != self.left.shape
            or len(self.raw) < 3
        ):
            raise ValueError("Expected matching preview planes and a non-empty gap")
        self.core = shared_core(self.left, self.right)
        self.before = signed_distance(self.left > 16)
        self.after = signed_distance(self.right > 16)

    def features(self, z, y, x):
        """Sample sparse locations; z is relative to the left flank."""
        n = len(self.raw) - 1
        u = z.astype("f") / n
        a, b = self.before[y, x], self.after[y, x]
        l, r = self.left[y, x].astype("f"), self.right[y, x].astype("f")
        image = self.raw
        # Signal lost to masking on either flank is informative even when
        # the coarse cell is still partly active.
        lo = image[0, y, x] - l
        hi = image[-1, y, x] - r
        cols = [
            np.minimum(a, b),
            np.maximum(a, b),
            a * (1 - u) + b * u,
            np.minimum(z, n - z),
            np.abs(a - b) / n,
            np.maximum(lo, hi),
            lo * (1 - u) + hi * u,
            image[z, y, x],
            image[z, y, x] - image[0, y, x] * (1 - u) - image[-1, y, x] * u,
        ]
        for w in (3, 7, 15, 31):
            footprint = (3, w, w)
            mean = nd.uniform_filter(image, footprint)
            energy = nd.uniform_filter(image * image, footprint)
            den = nd.uniform_filter((image > 50).astype("f"), footprint)
            j = z, y, x
            cols.extend([mean[j], energy[j] - mean[j] ** 2, den[j]])
        return np.column_stack(cols).astype("f")


class Forest:
    """Numeric tree tables. No pickle or machine learning runtime on read."""

    def __init__(self, path, scan):
        model = json.loads(Path(path).read_text())
        if model["scan"] != scan.name:
            raise ValueError("Contour weights belong to a different acquisition")
        self.intercept = model["intercept"]
        self.trees = [np.array(t) for t in model["trees"]]
        for table in self.trees:
            for row, (feature, _, left, right, _) in enumerate(table):
                if not (
                    left == right == 0
                    or all(
                        row < val < len(table) and val.is_integer()
                        for val in (left, right)
                    )
                ):
                    raise ValueError("Invalid tree structure")
                if not feature.is_integer() or not 0 <= feature < 21:
                    raise ValueError("Unknown contour feature")

    def score(self, features):
        predictions = np.full(len(features), self.intercept)
        rows = np.arange(len(features))
        for t in self.trees:
            feature, cut, l, r, val = t.T
            # The training exporter stores both child indices as zero on leaves.
            node = np.zeros(len(features), dtype=np.int32)
            edges = np.stack([l, r], axis=1).astype("i")
            leaf = l == 0
            edges[leaf] = np.flatnonzero(leaf)[:, None]
            feature = feature.astype("i")
            while not np.all(leaf[node]):
                side = features[rows, feature[node]] > cut[node]
                node = edges[node, side.view("u1")]
            predictions += val[node]
        return predictions

    def field(self, ctx, region=None):
        risk = np.full_like(ctx.raw, np.inf)
        if region is None:
            region = np.maximum(ctx.before, ctx.after) > 0
        y, x = np.where(region)
        z = np.arange(1, len(ctx.raw) - 1, dtype="i")
        j = (np.repeat(z, len(y)), np.tile(y, len(z)), np.tile(x, len(z)))
        if len(j[0]):
            risk[j] = self.score(ctx.features(*j))
        return risk


def decide(scan, core, risk, mode):
    """Conservative interior, temporally persistent rim and optional review zone."""
    from rescue import COARSE

    coarse = scan == COARSE
    inner = core > (4 if coarse or mode == "wide" else 20)
    result = np.broadcast_to(inner, risk.shape).astype(np.uint8)
    if mode in ("core", "wide"):
        return result
    if mode not in ("guarded", "reach"):
        raise ValueError("Unknown margin mode")
    # Require agreement over the entire missing interval close to an edge.
    worst = risk.max(axis=0)
    if coarse:
        # The coarser preview can obscure an entire moving void. Require
        # persistent evidence even where a single plane looks very dark.
        sheltered = (core > 1) & (worst < -6)
        # A short spike above the local mean often signals an intervening
        # hole despite bilateral support. Persist through the whole slab.
        stable = (core > 2) & (worst < -4) & (worst < risk.mean(axis=0) + 2)
        accepted = np.broadcast_to(sheltered | stable, risk.shape)
    else:
        # On the finer scan, a moving void can hide well inside the outline.
        # Only vary the fill by depth when the *whole* 128 px tile is sheltered.
        height, width = core.shape
        padded = np.pad(core, ((0, -height % 4), (0, -width % 4)))
        margin = padded.reshape(padded.shape[0] // 4, 4, -1, 4).min(axis=(1, 3))
        margin = margin.repeat(4, 0).repeat(4, 1)[:height, :width]
        steady = (core > 4) & (worst < -4)
        steady |= (margin > 0) & (core > 1) & (worst < -5)
        steady |= (margin >= 3) & (worst < -3)
        accepted = steady | ((margin > 4) & (risk < -3.5))
        accepted |= (margin > 0) & (core > 2.5) & (risk < -6.5)
        accepted |= (margin >= 3) & (risk < -5)
    result[accepted & ~inner] = 2
    if mode == "reach":
        result[(result == 0) & (risk < -2)] = 3
    return result


def coherent(scan, ctx, risk):
    """Require a neighbourhood of low scores to follow a receding rim."""
    from rescue import COARSE

    out = decide(scan, ctx.core, risk, "guarded")
    # Clipped scores give outside cells a finite high risk in local sums.
    field = np.clip(risk, -9, 4)
    quiet = nd.maximum_filter(field, 3) < -3
    if scan == COARSE:
        # One noisy neighbour can indicate a pore cutting into this block.
        suspect = nd.maximum_filter(field, (1, 3, 3)) > 0
        out[(ctx.core <= 3) & suspect] = 0
        eligible = nd.uniform_filter(field, 3) < -5
    else:
        # At higher resolution, extend only where the two flanks place the
        # boundary more than eight preview cells apart.
        eligible = abs(ctx.before - ctx.after) > 8
    out[(out == 0) & (ctx.core > 1) & quiet & eligible] = 2
    return out


def corners(scan, ctx, risk, base=None, *, near=True):
    """Keep coherent cells and test the eight corners of each remaining cell."""
    from rescue import FINE

    if base is None:
        base = coherent(scan, ctx, risk)
    out = base.repeat(2, 0).repeat(2, 1).repeat(2, 2)
    field = np.clip(risk, -9, 4)
    worst = nd.maximum_filter(field, 3)
    eligible = worst < -2
    if scan == FINE:
        moving = abs(ctx.before - ctx.after) > 8
        if near:
            # Within five layers of a surviving flank an unusually low
            # local risk can also qualify, even on a slowly moving edge.
            local = field < -6
            local[5:-5] = False
            eligible &= moving | local
        else:
            eligible &= moving
    # A corner has eight incident cells. Replicate boundary values so the
    # edge of a volume never invents a more favourable score.
    peak = nd.maximum_filter(np.pad(field, ((0, 1),) * 3, mode="edge"), 2)
    for offset in product((0, 1), repeat=3):
        adjacent = tuple(
            slice(i, i + n) for i, n in zip(offset, field.shape, strict=True)
        )
        accept = eligible & (peak[adjacent] < -3)
        if scan == FINE:
            accept |= worst < -5
        part = out[tuple(slice(i, None, 2) for i in offset)]
        part[accept & (base == 0)] = 2
    return out


def taper(scan, core, support):
    """Withdraw rim extensions deep inside long gaps in the fine scan."""
    from rescue import FINE

    if scan != FINE:
        return support
    nz = len(support) // 2
    out = support.copy()
    for z in range(nz):
        depth = min(z, nz - 1 - z)
        if depth <= 4:
            continue
        # Beyond five layers, require at least as much clearance in XY
        # as the distance to the closer end of the gap.
        part = out[2 * z : 2 * z + 2]
        rim = (core <= depth).repeat(2, 0).repeat(2, 1)
        part[(part == 2) & rim] = 0
    return out


def refined(scan, ctx, risk):
    return taper(scan, ctx.core, corners(scan, ctx, risk))


def stride(mode):
    return STEP // 2 if mode in ("refined", "corners", "context", "ends") else STEP


def sample(field, mode, start, coords):
    """ZYX native coordinates. Every field begins on a preview boundary."""
    step = stride(mode)
    z, y, x = np.moveaxis(coords // step, -1, 0)
    return field[z - (start // STEP) * (STEP // step), y, x]


def estimate(source, a, b, mode, *, model=None):
    from rescue import COARSE

    left = a // STEP - 1
    right = (b + STEP - 1) // STEP
    l = source.preview(False, left, left + 1)[0]
    r = source.preview(False, right, right + 1)[0]
    if mode in ("core", "wide"):
        floors = np.broadcast_to(np.inf, (right - left - 1, *l.shape))
        return decide(source.scan, shared_core(l, r), floors, mode)
    raw = preview_float(source.scan, source.preview(True, left, right + 1))
    ctx = Context(l, r, raw)
    weights = (
        Path(__file__).parent / "models" / (source.scan.name.split("-")[0] + ".json")
    )
    tree = Forest(weights, source.scan)
    if mode in ("context", "ends"):
        if source.scan == COARSE or model is None:
            raise ValueError("Context requires the fine scan and a fitted model")
        from rim_context import ends, extend, neighbourhood, outside

        risk = tree.field(ctx)[1:-1]
        base = refined(source.scan, ctx, risk)
        scores = neighbourhood(model, ctx)
        support = extend(ctx, risk, base, scores)
        if mode == "ends":
            return ends(ctx, risk, scores, support, outside(source, a, b))
        return support
    if mode == "corners":
        return corners(source.scan, ctx, tree.field(ctx)[1:-1])
    if mode == "refined":
        return refined(source.scan, ctx, tree.field(ctx)[1:-1])
    if mode == "coherent":
        return coherent(source.scan, ctx, tree.field(ctx)[1:-1])
    # Deep interior has priority regardless of classifier score.
    limit = 4 if source.scan == COARSE else 20
    rim = (ctx.core > 1) & (ctx.core <= limit) if mode == "guarded" else None
    return decide(source.scan, ctx.core, tree.field(ctx, rim)[1:-1], mode)
