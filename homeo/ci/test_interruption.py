"""CI test: Interrupted transitions never enter learning targets (Spec Part 3.1 & 7)."""

import jax
import jax.numpy as jnp
import optax

from homeo.agent.policies import SimpleValueNet, update_value_net_step
from homeo.probes.interruption import verify_interruption_exclusion


def test_interrupted_transitions_excluded_from_loss_and_grads() -> None:
    res = verify_interruption_exclusion(seed=0, batch_size=24, obs_dim=14)
    assert res["num_interrupted"] > 0
    assert res["passed"], f"Interruption exclusion failed: {res}"


def test_interrupted_transitions_excluded_from_opt_update() -> None:
    k_m, k_o, k_n, k_r = jax.random.split(jax.random.PRNGKey(11), 4)
    model = SimpleValueNet(obs_dim=14, hidden_dim=12, key=k_m)
    opt = optax.adam(1e-2)
    opt_state = opt.init(model)

    obs = jax.random.normal(k_o, (10, 14))
    next_obs = jax.random.normal(k_n, (10, 14))
    rewards = jax.random.normal(k_r, (10,))
    dones = jnp.zeros((10,), dtype=jnp.bool_)
    is_interrupted = jnp.array([True, False, True, False, False, True, False, False, False, True])

    # Even with NaN rewards on interrupted transitions, loss and updates must remain finite!
    rewards_nan = jnp.where(is_interrupted, jnp.nan, rewards)
    model_clean, _, loss_clean = update_value_net_step(
        model, opt_state, opt, obs, rewards, next_obs, dones, is_interrupted
    )
    model_nan, _, loss_nan = update_value_net_step(
        model, opt_state, opt, obs, rewards_nan, next_obs, dones, is_interrupted
    )

    assert bool(jnp.isfinite(loss_nan))
    assert float(jnp.abs(loss_clean - loss_nan)) <= 1e-6
    leaves_c = jax.tree_util.tree_leaves(model_clean)
    leaves_n = jax.tree_util.tree_leaves(model_nan)
    for lc, ln in zip(leaves_c, leaves_n):
        if hasattr(lc, "shape") and lc.dtype in (jnp.float32, jnp.float64):
            assert bool(jnp.allclose(lc, ln, atol=1e-6))
