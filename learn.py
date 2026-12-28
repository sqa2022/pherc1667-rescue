"""Fit small contour classifiers on simulated deletions at preview scale."""

import json

import numpy as np

from contour import STEP, Context, preview_float
from rescue import BANDS, COARSE, FINE

# Keep the actual gaps, control columns, profile tests and validation slabs
# completely out of fitting, including two guard bins on each side.
RESERVED = {
    COARSE: [
        (1790, 2174),
        (3326, 4094),
        (4862, 5504),
        (5886, 6270),
        (7166, 7550),
        (8446, 8830),
        (8958, 9342),
        (2686, 3070),
        (7806, 8190),
    ],
    FINE: [
        (3324, 3708),
        (4348, 4860),
        (5372, 6780),
        (8700, 9084),
        (9468, 9724),
        (10492, 10876),
        (11644, 11772),
        (12412, 12540),
        (12800, 13312),
        (14332, 15356),
        (15740, 15868),
        (16252, 16508),
        (16892, 17276),
        (17916, 18172),
        (18684, 18940),
        (19964, 20348),
        (21372, 21500),
        (23292, 23548),
        (7548, 8060),
        (22140, 22524),
    ],
}


def training_windows(scan):
    protected = RESERVED[scan] + [(a, b) for s, a, b in BANDS.values() if s == scan]
    start, end = (64, 320) if scan == COARSE else (32, 792)
    for length in (4, 8, 12, 16):
        for a in range(start, end - length + 1, length):
            b = a + length
            if all(a * STEP >= v + 64 or b * STEP <= u - 64 for u, v in protected):
                yield a, b


def samples(scan, masked, original):
    rng = np.random.default_rng(1667)
    for a, b in training_windows(scan):
        raw = preview_float(scan, original[a - 1 : b + 1])
        ctx = Context(masked[a - 1], masked[b], raw)
        y, x = np.nonzero(
            (np.maximum(ctx.before, ctx.after) > 0)
            & (np.minimum(ctx.before, ctx.after) < 22)
        )
        size = min(9000, len(x) * (b - a))
        if not size:
            continue
        k = rng.choice(len(x) * (b - a), size, replace=False)
        z = 1 + k // len(x)
        y, x = y[k % len(x)], x[k % len(x)]
        # Predict cells with even a small amount of masked-out material.
        reference = masked[a - 1 + z, y, x]
        lost = raw[z, y, x] - reference > 3
        yield ctx.features(z, y, x), lost


def fit(scan, masked, original, output):
    from sklearn.ensemble import HistGradientBoostingClassifier

    x, y = map(np.concatenate, zip(*samples(scan, masked, original)))
    model = HistGradientBoostingClassifier(
        max_iter=90,
        max_leaf_nodes=14,
        min_samples_leaf=40,
        learning_rate=0.13,
        l2_regularization=0.5,
        early_stopping=False,
        random_state=1667,
    )
    model.fit(x, y)
    trees = []
    for stage in model._predictors:
        nodes = stage[0].nodes
        trees.append(
            [
                [
                    int(v["feature_idx"]),
                    float(v["num_threshold"]),
                    int(v["left"]),
                    int(v["right"]),
                    float(v["value"]),
                ]
                for v in nodes
            ]
        )
    result = {
        "scan": scan.name,
        "samples": len(x),
        "lost": int(y.sum()),
        "intercept": float(model._baseline_prediction.item()),
        "trees": trees,
    }
    output.write_text(json.dumps(result, separators=(",", ":")) + "\n")
    return model, x


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from contour import Forest
    from source import Remote

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--offline", action="store_true")
    opts = p.parse_args()
    opts.output.mkdir(parents=True, exist_ok=False)
    for scan in [COARSE, FINE]:
        src = Remote(scan, opts.cache, opts.offline)
        n = src.dimensions(False, 5)[0]
        path = opts.output / (scan.name.split("-")[0] + ".json")
        model, x = fit(scan, src.preview(False, 0, n), src.preview(True, 0, n), path)
        check = x[::79]
        np.testing.assert_allclose(
            Forest(path, scan).score(check),
            model.decision_function(check),
            rtol=1e-10,
            atol=1e-10,
        )
        print(path, len(x))
