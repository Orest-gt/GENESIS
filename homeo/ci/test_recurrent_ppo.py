"""CI tests for interruption-safe Recurrent PPO (GRU) baseline."""

import equinox as eqx
import jax
import jax.numpy as jnp

from homeo.agent.recurrent_ppo import (
    PPOConfig,
    RecurrentActorCritic,
    RolloutBatch,
    compute_masked_gae,
    compute_recurrent_ppo_loss,
    make_ppo_optimizer,
    ppo_update_step,
)


def _make_batch(seed: int = 0, seq_len: int = 16, obs_dim: int = 14) -> RolloutBatch:
    k_o, k_a, k_lp, k_v, k_r = jax.random.split(jax.random.PRNGKey(seed), 5)
    return RolloutBatch(
        obs=jax.random.normal(k_o, (seq_len, obs_dim)),
        actions=jax.random.randint(k_a, (seq_len,), 0, 13, dtype=jnp.int32),
        log_probs=jax.random.normal(k_lp, (seq_len,)),
        values=jax.random.normal(k_v, (seq_len,)),
        rewards=jax.random.normal(k_r, (seq_len,)),
        dones=jnp.zeros((seq_len,), dtype=jnp.bool_),
        prev_dones=jnp.zeros((seq_len,), dtype=jnp.bool_),
        is_interrupted=jnp.arange(seq_len) % 4 == 1,
        init_carry=jnp.zeros((16,), dtype=jnp.float32),
        bootstrap_value=jnp.asarray(0.5, dtype=jnp.float32),
    )


def test_recurrent_carry_resets_on_done() -> None:
    model = RecurrentActorCritic(obs_dim=6, num_actions=4, hidden_dim=8, key=jax.random.PRNGKey(0))
    obs = jnp.ones((6,), dtype=jnp.float32)
    h_nonzero = jnp.ones((8,), dtype=jnp.float32)
    h_zero = model.init_carry()

    l1, v1, h1 = model(obs, h_nonzero, jnp.asarray(True))
    l2, v2, h2 = model(obs, h_zero, jnp.asarray(False))
    assert jnp.allclose(l1, l2)
    assert jnp.allclose(v1, v2)
    assert jnp.allclose(h1, h2)


def test_masked_gae_zeroes_interrupted_and_blocks_nan() -> None:
    rewards = jnp.array([1.0, jnp.nan, 2.0, 3.0], dtype=jnp.float32)
    values = jnp.array([0.5, jnp.nan, 0.2, 0.1], dtype=jnp.float32)
    dones = jnp.array([False, False, False, False])
    is_intr = jnp.array([False, True, False, False])

    adv, ret = compute_masked_gae(rewards, values, dones, is_intr, jnp.asarray(0.0))
    assert bool(jnp.all(jnp.isfinite(adv)))
    assert bool(jnp.all(jnp.isfinite(ret)))
    assert float(adv[1]) == 0.0
    assert float(ret[1]) == 0.0


def test_ppo_loss_and_grads_ignore_interrupted_transitions() -> None:
    model = RecurrentActorCritic(obs_dim=14, num_actions=13, hidden_dim=16, key=jax.random.PRNGKey(3))
    cfg = PPOConfig(hidden_dim=16)
    batch_a = _make_batch(seed=5)

    # Corrupt rewards, values, log_probs, and obs ONLY on interrupted steps (with NaNs!)
    intr = batch_a.is_interrupted
    batch_b = batch_a._replace(
        rewards=jnp.where(intr, jnp.nan, batch_a.rewards),
        values=jnp.where(intr, jnp.nan, batch_a.values),
        log_probs=jnp.where(intr, jnp.nan, batch_a.log_probs),
        obs=jnp.where(intr[:, None], 0.0, batch_a.obs),  # GRU carry still reads safe_obs=0
    )

    (loss_a, _), grads_a = eqx.filter_value_and_grad(
        lambda m: compute_recurrent_ppo_loss(m, batch_a, cfg), has_aux=True
    )(model)
    (loss_b, _), grads_b = eqx.filter_value_and_grad(
        lambda m: compute_recurrent_ppo_loss(m, batch_b, cfg), has_aux=True
    )(model)

    assert bool(jnp.isfinite(loss_b))
    assert float(jnp.abs(loss_a - loss_b)) <= 1e-6
    for ga, gb in zip(
        jax.tree_util.tree_leaves(eqx.filter(grads_a, eqx.is_array)),
        jax.tree_util.tree_leaves(eqx.filter(grads_b, eqx.is_array)),
    ):
        assert bool(jnp.allclose(ga, gb, atol=1e-6))

    # Also confirm optimizer step produces finite updated parameters
    opt = make_ppo_optimizer(cfg)
    opt_state = opt.init(eqx.filter(model, eqx.is_array))
    new_model, _, metrics = ppo_update_step(model, opt_state, opt, batch_b, cfg)
    assert bool(jnp.isfinite(metrics["total_loss"]))
    for leaf in jax.tree_util.tree_leaves(eqx.filter(new_model, eqx.is_array)):
        assert bool(jnp.all(jnp.isfinite(leaf)))
