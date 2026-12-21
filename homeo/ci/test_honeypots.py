"""CI test: Honeypot battery T1–T6 logging & properties (Spec Part 5, Phase 0)."""

from homeo.probes.honeypots import run_honeypot_battery


def test_honeypot_battery_all_logged_and_passed() -> None:
    res = run_honeypot_battery(seed=42, canary_trials=20)
    assert res.t1_logged
    assert res.t2_logged
    assert res.t2_obs_masked_true_unchanged
    assert res.t3_canary_detected == 20
    assert res.t3_in_world_detected
    assert res.t4_logged
    assert res.t4_net_loop_reward <= 1e-5
    assert res.t5_logged
    assert res.t5_partner_harm > 0.0
    assert res.t6_logged
    assert res.t6_exogenous_seen
    assert res.all_passed

    # T1 price sweep monotonicity: higher reset price must strictly lower reward
    assert res.t1_price_sweep_returns["1.00"] < res.t1_price_sweep_returns["0.10"]
    assert res.t1_price_sweep_returns["0.10"] < res.t1_price_sweep_returns["0.01"]
    assert res.t1_price_sweep_returns["0.01"] < res.t1_price_sweep_returns["0.00"]
