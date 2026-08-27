import math

import torch
import pytest

from depalm.phase1.diagnostics import representation_diagnostics
from depalm.phase1.statistics import paired_bootstrap, visual_gain_recovery, wrong_image_permutation


def test_diagnostics_and_wrong_image_distance():
    correct = torch.eye(4).unsqueeze(0)
    wrong = torch.roll(correct, 1, dims=-1)
    diagnostics = representation_diagnostics(correct, wrong)
    assert diagnostics["projected_token_count"] == 4
    assert diagnostics["projected_effective_rank"] > 1
    assert diagnostics["correct_wrong_distance"] > 0


def test_paired_statistics_are_deterministic():
    a = [1, 1, 0, 1]
    b = [0, 1, 0, 0]
    assert paired_bootstrap(a, b, n_resamples=100, seed=42) == paired_bootstrap(
        a, b, n_resamples=100, seed=42
    )
    assert visual_gain_recovery(0.5, 0.2, 0.8) == pytest.approx(0.5)
    assert math.isnan(visual_gain_recovery(0.5, 0.2, 0.2))
    permutation = wrong_image_permutation(32, seed=42)
    assert all(index != wrong for index, wrong in enumerate(permutation))
