"""Measure ink discrimination in the 7A gap using transferred surface traces."""

import argparse
import csv
from pathlib import Path

import numpy as np

from overlay import Overlay
from rescue import COARSE, SIDE

MODES = ("before", "core", "guarded", "coherent", "reach", "donor")
EDGE_MODES = ("refined", "context")


def paired_tiles(positions, ink, margin=8):
    """Use the same positions for every repair, away from cube boundaries."""
    if margin < 0 or margin > 60:
        raise ValueError("Invalid margin")
    valid = np.isfinite(positions).all(1)
    index = np.flatnonzero(valid & (positions[:, 0] >= 4224) & (positions[:, 0] < 4605))
    # A 128-voxel Stos crop with field_stride=4 supports positions 0..124.
    local = positions[index] % SIDE
    index = index[((local >= margin) & (local <= 124 - margin)).all(axis=1)]
    keys, which = np.unique(
        (positions[index] // SIDE).astype(int), axis=0, return_inverse=True
    )
    for n, key in enumerate(keys):
        members = index[which == n]
        if ink[members].any() and not ink[members].all():
            yield tuple(map(int, key)), members


def validity(cube):
    """Stos uses non-empty 8 by 8 XY tiles, independently at each Z."""
    if cube.shape != (SIDE,) * 3:
        raise ValueError("Expected a full native CT tile")
    flags = cube.reshape(SIDE, SIDE // 8, 8, SIDE // 8, 8).any(axis=(2, 4))
    return flags.repeat(8, axis=1).repeat(8, axis=2)


def score_tile(cube, points, predict):
    mask = validity(cube)
    supported = mask[tuple(np.floor(points + 0.5).astype(int).T)]
    scores = np.full(len(points), np.nan)
    if supported.any():
        scores[supported] = predict(cube, mask, points[supported])
        if not np.isfinite(scores[supported]).all():
            raise ValueError("Model produced invalid ink scores")
    return scores


def comparison(scores, ink):
    """Every local ink/blank pair stays in the denominator. Missing -> tie."""
    pos, neg = scores[ink], scores[~ink]
    if not len(pos) or not len(neg):
        raise ValueError("A paired tile needs both labels")
    delta = pos[:, None] - neg
    pairs = delta.size
    scored = int(np.isfinite(delta).sum())
    wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
    return {
        "ink": len(pos),
        "blank": len(neg),
        "ink_seen": int(np.isfinite(pos).sum()),
        "blank_seen": int(np.isfinite(neg).sum()),
        "pairs": pairs,
        "scored": scored,
        "wins": wins,
        "losses": losses,
        "concordance": 0.5 + (wins - losses) / (2 * pairs),
    }


def four_views(predict):
    """Rotate in XY about the native cube center, not the field center."""

    def averaged(cube, mask, query):
        result = []
        for k in range(4):
            x = np.ascontiguousarray(np.rot90(cube, k, (1, 2)))
            active = np.ascontiguousarray(np.rot90(mask, k, (1, 2)))
            result.append(predict(x, active, query))
            query = np.column_stack((query[:, 0], SIDE - 1 - query[:, 2], query[:, 1]))
        return np.mean(result, axis=0)

    return averaged


def restrict(scores, cube, points):
    """Allow wider context at inference, but require support at each query."""
    active = validity(cube)[tuple(np.floor(points + 0.5).astype(int).T)]
    return np.where(active, scores, np.nan)


def evaluate(source, positions, ink, predict, modes=MODES):
    """Do not send ink labels, trace IDs or high-resolution images to Stos."""
    required = set(modes) - {"before", "donor", "context"}
    if "context" in modes:
        required.update(("refined", "reach"))
    readers = {mode: Overlay(source, mode) for mode in required}
    for key, idx in paired_tiles(positions, ink):
        same = []
        for mode in modes:
            if mode == "before":
                cube = source.tile(False, key)
            elif mode == "donor":
                cube = source.scan.window(source.tile(True, key))
            elif mode == "context":
                cube = readers["reach"].block(key).after
            else:
                cube = readers[mode].block(key).after
            scores = next((s for c, s in same if np.array_equal(c, cube)), None)
            if scores is None:
                scores = score_tile(cube, positions[idx] % SIDE, predict)
                same.append((cube, scores))
            if mode == "context":
                scores = restrict(
                    scores, readers["refined"].block(key).after, positions[idx] % SIDE
                )
            yield key, mode, idx, scores


def detector(api, checkpoint, device="cpu"):
    """Use the official linear-head Stos model with restricted weight loading."""
    import torch

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = api.stos(api.config_from_settings(state["settings"]))
    if (
        model.field_stride != 4
        or model.config.view_side != SIDE
        or model.ink_head != "linear"
    ):
        raise ValueError("Expected the Stos fs4 linear 128-cube checkpoint")
    model.load_state_dict(state["teacher"])
    model.to(device).eval()

    @torch.inference_mode()
    def predict(cube, mask, query):
        x = torch.tensor(cube, dtype=torch.float32, device=device) / 255
        valid = torch.as_tensor(mask, device=device)
        coords = torch.as_tensor(query, dtype=torch.float32, device=device)
        field = model(x[None], valid[None])[0]
        features = api.sample_field(field, coords, model.field_stride)
        return api.ink_logits(model.ink, features).cpu().numpy()

    return predict


def run(source, selection, predict, out, modes=MODES):
    positions, ink = selection["positions"], selection["ink"]
    writer = None
    with Path(out).open("x", newline="") as f:
        for key, mode, idx, scores in evaluate(source, positions, ink, predict, modes):
            row = dict(
                tile="-".join(map(str, key)), mode=mode, **comparison(scores, ink[idx])
            )
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    import stos_model

    from source import Remote

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("selection", type=Path)
    cli.add_argument("weights", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--single", action="store_true")
    cli.add_argument(
        "--edge",
        action="store_true",
        help="Score refined with and without wider context",
    )
    args = cli.parse_args()
    predict = detector(stos_model, args.weights, args.device)
    if not args.single:
        predict = four_views(predict)
    with np.load(args.selection) as selection:
        run(
            Remote(COARSE, args.cache, args.offline),
            selection,
            predict,
            args.out,
            EDGE_MODES if args.edge else MODES,
        )
