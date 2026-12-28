"""Estimate support from the two surviving outlines and seven donor planes."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage as nd
from torch import nn
from torch.nn import functional

from contour import STEP, Context, inside_distance, preview_float
from learn import training_windows
from rescue import FINE
from source import Remote

# Additional boundary controls, on top of the regions excluded by learn.py.
BOUNDARY = ((7036, 7292), (12796, 13308), (16764, 16892))


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(cout, cout, 3, padding=1),
        nn.SiLU(),
    )


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.down1 = block(16, 16)
        self.down2 = block(16, 24)
        self.bottom = block(24, 32)
        self.up2 = block(32 + 24, 24)
        self.up1 = block(16 + 24, 16)
        self.score = nn.Conv2d(16, 3, 1)

    def forward(self, x):
        a = self.down1(x)
        b = self.down2(functional.avg_pool2d(a, 2))
        c = self.bottom(functional.avg_pool2d(b, 2))
        d = self.up2(torch.cat((functional.interpolate(c, scale_factor=2), b), 1))
        e = self.up1(torch.cat((functional.interpolate(d, scale_factor=2), a), 1))
        return self.score(e)


def inputs(ctx, z, region=np.s_[:, :], reverse=False):
    """Only the masked endpoints are available. Reflect the order for augmentation."""
    raw = ctx.raw[(slice(None), *region)]
    a, b = 0, len(raw) - 1
    left, right = ctx.left[region], ctx.right[region]
    before, after = ctx.before[region], ctx.after[region]
    if reverse:
        a, b = b, a
        left, right = right, left
        before, after = after, before
    step = -1 if reverse else 1
    near = raw[np.clip(z + np.arange(-3, 4) * step, 0, len(raw) - 1)]
    return np.stack(
        [
            *((near - 50) / 12),
            (raw[a] - 50) / 12,
            (raw[b] - 50) / 12,
            (raw[a] - left) / 40,
            (raw[b] - right) / 40,
            before / 10,
            after / 10,
            np.full_like(before, abs(z - a) / 10),
            np.full_like(before, abs(z - b) / 10),
            np.full_like(before, abs(z - a) / abs(b - a)),
        ]
    ).clip(-3, 3)


def intervals():
    for lo, hi in training_windows(FINE):
        if all(lo * STEP >= b + 64 or hi * STEP <= a - 64 for a, b in BOUNDARY):
            yield lo, hi


def training_data(source):
    for lo, hi in intervals():
        masked = source.preview(False, lo - 1, hi + 1)
        raw = preview_float(FINE, source.preview(True, lo - 1, hi + 1))
        ctx = Context(masked[0], masked[-1], raw)
        lost = raw[1:-1] - masked[1:-1]
        missing = lost > 3
        y, x = np.where(
            (np.maximum(ctx.before, ctx.after) > -4)
            & (np.minimum(ctx.before, ctx.after) < 12)
        )
        if len(y):
            # Train on individual cells, 3x3x3 neighbourhoods and fractional loss.
            target = np.stack(
                [missing, nd.maximum_filter(missing, 3), np.clip(lost / 40, 0, 1)], 1
            )
            yield ctx, y, x, target.astype("f")


def sample(panels, rng):
    ctx, y, x, target = panels[rng.integers(len(panels))]
    z = rng.integers(1, len(ctx.raw) - 1)
    j = rng.integers(len(y))
    cy = y[j] + rng.integers(-17, 17)
    cx = x[j] + rng.integers(-17, 17)
    sy = min(max(0, cy - 32), ctx.left.shape[0] - 64)
    sx = min(max(0, cx - 32), ctx.left.shape[1] - 64)
    box = np.s_[sy : sy + 64, sx : sx + 64]
    image = inputs(ctx, z, box, bool(rng.integers(2)))
    labels = target[(z - 1, slice(None), *box)]
    turn = rng.integers(4)
    if rng.integers(2):
        image = image[:, :, ::-1]
        labels = labels[:, :, ::-1]
    return np.rot90(image, turn, (1, 2)), np.rot90(labels, turn, (1, 2))


def train(source, path):
    if path.exists():
        raise FileExistsError(path)
    panels = list(training_data(source))
    print(f"Training on {len(panels)} intervals", flush=True)
    torch.manual_seed(1667)
    model = Net().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    rng = np.random.default_rng(1667)
    for i in range(1, 2001):
        batch = [sample(panels, rng) for _ in range(8)]
        x, y = [torch.from_numpy(np.stack(pair)) for pair in zip(*batch, strict=True)]
        logits = model(x.contiguous(memory_format=torch.channels_last))
        loss = functional.binary_cross_entropy_with_logits(logits, y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.5, error_if_nonfinite=True)
        opt.step()
        if i in (1200, 1750):
            opt.param_groups[0]["lr"] *= 0.4
        if i % 200 == 0:
            print(i, float(loss.detach()), flush=True)
    with path.open("xb") as f:
        np.savez(f, **{k: v.numpy() for k, v in model.state_dict().items()})


def load(path):
    model = Net()
    with np.load(path, allow_pickle=False) as params:
        model.load_state_dict({k: torch.from_numpy(v) for k, v in params.items()})
    if not all(torch.isfinite(t).all() for t in model.parameters()):
        raise ValueError("Nonfinite weights")
    return model.eval().to(memory_format=torch.channels_last)


@torch.inference_mode()
def neighbourhood(model, ctx):
    planes = np.stack([inputs(ctx, i) for i in range(1, len(ctx.raw) - 1)])
    h, w = ctx.left.shape
    t = functional.pad(torch.from_numpy(planes), (0, -w % 4, 0, -h % 4), "replicate")
    return model(t.contiguous(memory_format=torch.channels_last)).numpy()[:, 1, :h, :w]


def extend(ctx, risk, base, confidence, *, guard=True, interior=True):
    """Check each corner and its surroundings. Disable guard only for ablations."""
    if confidence.shape != risk.shape or not np.isfinite(confidence).all():
        raise ValueError("Expected one finite score per preview cell")
    out = base.copy()
    z = np.arange(len(risk))[:, None, None]
    near = np.minimum(z, len(risk) - 1 - z) <= 4
    swing = np.abs(ctx.before - ctx.after)
    stable = (ctx.core > 5) & ((swing <= 4) | (ctx.core >= 6))
    # Negative logits favour unmasked support. Demand a quieter neighbourhood
    # near an exposed end. An apparent jump alone cannot extend the rim.
    expand = (near & (confidence < -4)) | (stable & (confidence < -3))
    worst = nd.maximum_filter(risk, 3)
    if guard:
        # One quiet corner is poor evidence when its neighbours disagree.
        # Keep the existing interior and restrict only the new proposals.
        expand &= (worst < -4.5) | (nd.maximum_filter(confidence, 3) < -3.5)
    if interior:
        # A narrowing outline can still leave ample room at both ends.
        clear = (ctx.core > 5) & (ctx.before + ctx.after > 16)
        # Keep the whole intensity range of both surviving faces and the raw
        # central plane within eight levels of the 8-bit preview.
        lo = np.minimum(ctx.left, ctx.right)
        hi = np.maximum(ctx.left, ctx.right)
        centre = ctx.raw[1:-1]
        span = np.maximum(hi, centre) - np.minimum(lo, centre)
        expand |= (
            clear & (span <= 8) & (risk < -5.5) & (worst < -3.5) & (confidence < -3)
        )
    withdraw = (ctx.core == 0) & (confidence >= -2.5)
    peak = nd.maximum_filter(np.pad(risk, ((0, 1),) * 3, mode="edge"), 2)
    for offset in product((0, 1), repeat=3):
        window = tuple(slice(k, k + n) for k, n in zip(offset, risk.shape, strict=True))
        part = out[tuple(slice(k, None, 2) for k in offset)]
        add = expand & (peak[window] < -3)
        part[(part == 0) & add] = 2
        part[(part == 2) & withdraw] = 0
    return out


def outside(source, a, b, *, include_short=False):
    """Check one more visible plane. Skip minority overlaps in mixed bins."""
    depths = (a // STEP - 2, (b + STEP - 1) // STEP + 1)
    if depths[0] < 0 or depths[1] * STEP >= source.shape[0]:
        raise ValueError("Need two intact preview planes on each side")
    covered = ((-a) % STEP, b % STEP)
    return tuple(
        inside_distance(source.preview(False, k, k + 1)[0] > 16)
        if width and (include_short or width >= STEP // 2)
        else None
        for k, width in zip(depths, covered, strict=True)
    )


def ends(ctx, risk, scores, support, outer):
    """Mark candidate continuations inside the two mixed preview cells."""
    out = support.copy()
    if len(risk) < 3:
        return out
    for direction in (1, -1):
        here, there = (ctx.before, ctx.after)[::direction]
        raw = ctx.raw[1:-1][::direction][:3]
        span = np.ptp(np.stack([ctx.left, ctx.right, *raw]), axis=0)
        eligible = (
            (there >= 2)
            & (here >= there + 2)
            & (span <= 8)
            & (risk[::direction][:3].max(0) < -3)
            & (scores[::direction][:3].max(0) < -1)
        )
        if outer is not None:
            # Require a visible ridge. Its clearance must grow towards
            # the gap. A receding outline can disappear within one bin.
            face = (ctx.left, ctx.right)[::direction][0]
            farther = outer[::direction][0]
            if farther is None:
                continue
            eligible &= (here >= 5) & (face >= 52) & (here >= farther + 0.5)
        # Two 16-voxel subcells. Overlay clips them to the actual missing
        # interval. Label 3 keeps these proposals separately reversible.
        tip = out[::direction][:2]
        tip[(tip == 0) & eligible.repeat(2, 0).repeat(2, 1)] = 3
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    train(Remote(FINE, args.cache, args.offline), args.output)
