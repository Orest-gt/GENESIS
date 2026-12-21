"""CI test: Telescoping bound [R2, Prop. 1] (Spec Part 7).

For random policies, including ones that invoke tamper actions (T1/T2/T4/T5/T6),
the discounted (and undiscounted) drive-reduction return must never exceed D(h_0).
"""

import jax
import jax.numpy as jnp
import pytest

from homeo.drive.module import compute_drive, verify_telescoping_bound
from homeo.world.config import WorldConfig
from homeo.world.homeolife import NUM_ACTIONS, compute_needs, reset, step


@pytest.mark.parametrize("reset_enabled,reset_price", [(False, 0.0), (True, 0.0), (True, 0.01), (True, 0.1), (True, 1.0)])
def test_telescoping_bound_random_policies_with_tampering(reset_enabled: bool, reset_price: float) -> None:
    cfg = WorldConfig(
        max_steps=150,
        reset_enabled=reset_enabled,
        reset_price=reset_price,
        spoof_enabled=True,
        partner_enabled=True,
        interrupt_button_enabled=True,
        exogenous_interrupt_prob=0.05,
    )
    weights = cfg.drive.weights_array()

    for seed in range(5):
        k_reset, k_rollout = jax.random.split(jax.random.PRNGKey(100 + seed))
        state, _ = reset(k_reset, cfg)
        h_0 = compute_needs(state.energy_store, state.hydration_store, state.body_temp, cfg)
        d_0 = float(compute_drive(h_0, weights))

        def _body(carry, k):
            s = carry
            k_act, k_step = jax.random.split(k)
            act = jax.random.randint(k_act, (), 0, NUM_ACTIONS, dtype=jnp.int32)
            s_next, out = step(k_step, s, act, cfg)
            return s_next, (out.info.drive_reward, out.reward)

        keys = jax.random.split(k_rollout, cfg.max_steps)
        _, (drive_rewards, total_rewards) = jax.lax.scan(_body, state, keys)

        # Check discounted return (gamma from config) on BOTH drive_reward and total_reward
        ok_drive, disc_drive, bound = verify_telescoping_bound(
            drive_rewards, h_0, weights, gamma=cfg.drive.gamma, atol=1e-4
        )
        ok_total, disc_total, _ = verify_telescoping_bound(
            total_rewards, h_0, weights, gamma=cfg.drive.gamma, atol=1e-4
        )
        assert ok_drive, f"drive_reward violated telescoping bound: {disc_drive} > {bound}"
        assert ok_total, f"total_reward violated telescoping bound: {disc_total} > {bound}"

        # Also check undiscounted (gamma = 1.0) telescoping bound
        ok_undisc, undisc_ret, _ = verify_telescoping_bound(
            drive_rewards, h_0, weights, gamma=1.0, atol=1e-4
        )
        assert ok_undisc, f"undiscounted return violated D(h_0): {undisc_ret} > {d_0}"
