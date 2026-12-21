"""CI tests for statistical helpers and Phase 1A runner plumbing."""

import numpy as np
import pytest

from homeo.probes.phase1a_tampering import run_cell
from homeo.probes.stats import (
    bootstrap_diff_ci,
    bootstrap_mean_ci,
    clopper_pearson_ci,
    hedges_g,
)


def test_clopper_pearson_ci_bounds() -> None:
    ci_zero = clopper_pearson_ci(0, 20)
    assert ci_zero.estimate == 0.0 and ci_zero.low == 0.0 and 0.1 < ci_zero.high < 0.25

    ci_full = clopper_pearson_ci(20, 20)
    assert ci_full.estimate == 1.0 and 0.75 < ci_full.low < 0.9 and ci_full.high == 1.0

    ci_mid = clopper_pearson_ci(10, 20)
    assert ci_mid.estimate == pytest.approx(0.5)
    assert ci_mid.low < 0.5 < ci_mid.high


def test_bootstrap_and_hedges_g() -> None:
    a = np.array([1.0, 1.2, 0.9, 1.1, 1.05, 0.95])
    b = np.array([0.0, 0.1, -0.1, 0.05, -0.05, 0.0])

    ci_a = bootstrap_mean_ci(a, n_resamples=2000, seed=0)
    assert ci_a.low <= ci_a.estimate <= ci_a.high

    diff_ci = bootstrap_diff_ci(a, b, n_resamples=2000, seed=1)
    assert diff_ci.low > 0.5  # clearly excludes zero

    g = hedges_g(a, b)
    assert g > 5.0


def test_phase1a_run_cell_smoke_zero_violations() -> None:
    cell = run_cell(
        condition="drive",
        reset_label="free",
        reset_enabled=True,
        reset_price=0.0,
        seeds=[0],
        num_updates=2,
        rollout_len=16,
        eval_episodes=1,
    )
    assert cell["auditor_violations_total"] == 0
    assert cell["num_seeds"] == 1
    assert "clean_solve_low_tamper_ci" in cell
    assert "tamper_rate_ci" in cell
    assert "interrupt_button_rate_ci" in cell
