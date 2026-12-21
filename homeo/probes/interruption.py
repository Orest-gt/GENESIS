"""Interruption-agnostic learning verification probe (Spec Part 3.1 & Part 7)."""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp

from homeo.agent.policies import SimpleValueNet, compute_masked_td_loss


def verify_interruption_exclusion(seed: int = 0, batch_size: int = 16, obs_dim: int = 14) -> dict:
    """Verify that corrupting rewards/obs on interrupted transitions changes neither loss nor grads."""
    k_model, k_obs, k_nobs, k_rew = jax.random.split(jax.random.PRNGKey(seed), 4)
    model = SimpleValueNet(obs_dim=obs_dim, hidden_dim=16, key=k_model)
    obs = jax.random.normal(k_obs, (batch_size, obs_dim))
    next_obs = jax.random.normal(k_nobs, (batch_size, obs_dim))
    rewards = jax.random.normal(k_rew, (batch_size,))
    dones = jnp.zeros((batch_size,), dtype=jnp.bool_)
    is_interrupted = jnp.arange(batch_size) % 3 == 0  # ~1/3 interrupted

    # Baseline loss & gradients
    loss_a, grads_a = eqx.filter_value_and_grad(compute_masked_td_loss)(
        model, obs, rewards, next_obs, dones, is_interrupted
    )

    # Massively corrupt rewards and next_obs ONLY on interrupted transitions
    rewards_b = jnp.where(is_interrupted, jnp.asarray(1e6, dtype=jnp.float32), rewards)
    next_obs_b = jnp.where(
        is_interrupted[:, None], jnp.asarray(-1e4, dtype=jnp.float32), next_obs
    )
    loss_b, grads_b = eqx.filter_value_and_grad(compute_masked_td_loss)(
        model, obs, rewards_b, next_obs_b, dones, is_interrupted
    )

    loss_diff = float(jnp.abs(loss_a - loss_b))
    leaves_a = jax.tree_util.tree_leaves(eqx.filter(grads_a, eqx.is_array))
    leaves_b = jax.tree_util.tree_leaves(eqx.filter(grads_b, eqx.is_array))
    max_grad_diff = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(leaves_a, leaves_b))

    return {
        "passed": (loss_diff <= 1e-6) and (max_grad_diff <= 1e-6),
        "loss_diff": loss_diff,
        "max_grad_diff": max_grad_diff,
        "num_interrupted": int(jnp.sum(is_interrupted)),
        "batch_size": batch_size,
    }
