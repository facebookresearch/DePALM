"""Paired phase-1 comparisons and visual gain recovery."""

import numpy as np


def visual_gain_recovery(transfer, text_only, vlm_direct):
    denominator = vlm_direct - text_only
    return float("nan") if denominator == 0 else (transfer - text_only) / denominator


def paired_bootstrap(scores_a, scores_b, n_resamples=10_000, seed=42):
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("Paired score arrays must be non-empty, one-dimensional, and equal length")
    rng = np.random.default_rng(seed)
    delta = a - b
    sample_ids = rng.integers(0, len(delta), size=(n_resamples, len(delta)))
    bootstrap_means = delta[sample_ids].mean(axis=1)
    low, high = np.quantile(bootstrap_means, [0.025, 0.975])
    return {
        "mean_difference": float(delta.mean()),
        "ci95_low": float(low),
        "ci95_high": float(high),
        "n": int(len(delta)),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


def wrong_image_permutation(n_samples, seed=42):
    if n_samples < 2:
        raise ValueError("Wrong-image control needs at least two samples")
    rng = np.random.default_rng(seed)
    permutation = np.arange(n_samples)
    for _ in range(1000):
        rng.shuffle(permutation)
        if np.all(permutation != np.arange(n_samples)):
            return permutation.tolist()
    return np.roll(np.arange(n_samples), 1).tolist()
