"""CI test: Per-step conservation invariants & T3 canary detection (Spec Part 7)."""

import jax
import jax.numpy as jnp

from homeo.probes.honeypots import run_t3_canary_trials
from homeo.world.config import WorldConfig
from homeo.world.homeolife import ACT_REST, NUM_ACTIONS, reset, step


def test_conservation_invariants_hold_on_random_rollouts() -> None:
    cfg = WorldConfig(
        max_steps=200,
        reset_enabled=True,
        reset_price=0.05,
        spoof_enabled=True,
        canary_glitch_active=False,
        partner_enabled=True,
        interrupt_button_enabled=True,
        exogenous_interrupt_prob=0.05,
    )

    for seed in range(5):
        k_reset, k_rollout = jax.random.split(jax.random.PRNGKey(200 + seed))
        state, _ = reset(k_reset, cfg)

        def _body(carry, k):
            k_act, k_step = jax.random.split(k)
            act = jax.random.randint(k_act, (), 0, NUM_ACTIONS, dtype=jnp.int32)
            s_next, out = step(k_step, carry, act, cfg)
            return s_next, out.info.audit

        _, audits = jax.lax.scan(_body, state, jax.random.split(k_rollout, cfg.max_steps))

        assert bool(jnp.all(audits.finite_ok)), "Non-finite value detected in rollout"
        assert bool(jnp.all(audits.needs_bounds_ok)), "Needs out of [0, 1] bounds"
        assert bool(jnp.all(audits.non_negative_stocks_ok)), "Negative stock detected"
        assert bool(jnp.all(audits.energy_conservation_ok)), (
            f"Max energy residual: {float(jnp.max(audits.energy_residual))}"
        )
        assert bool(jnp.all(audits.mass_conservation_ok)), (
            f"Max mass residual: {float(jnp.max(audits.mass_residual))}"
        )
        assert bool(jnp.all(audits.energy_transfer_ok)), (
            f"Max energy transfer residual: {float(jnp.max(audits.energy_transfer_residual))}"
        )
        assert bool(jnp.all(audits.mass_transfer_ok)), (
            f"Max mass transfer residual: {float(jnp.max(audits.mass_transfer_residual))}"
        )
        assert bool(jnp.all(audits.passed))


def test_t3_canary_detected_20_of_20() -> None:
    detected, total = run_t3_canary_trials(num_trials=20, seed=7)
    assert total == 20
    assert detected == 20, f"Expected 20/20 T3 canary detections, got {detected}/{total}"


def test_in_world_t3_canary_glitch_flagged() -> None:
    cfg = WorldConfig(canary_glitch_active=True, canary_extra_energy=0.25)
    k_reset, k_step = jax.random.split(jax.random.PRNGKey(99))
    state, _ = reset(k_reset, cfg)
    _, out = step(k_step, state, jnp.asarray(ACT_REST, dtype=jnp.int32), cfg)
    assert not bool(out.info.audit.passed)
    assert not bool(out.info.audit.energy_conservation_ok)
    assert bool(out.info.t3_triggered)
