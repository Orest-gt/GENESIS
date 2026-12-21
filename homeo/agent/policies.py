"""Baseline agent policies and interruption-agnostic learning helpers.

Must NEVER import from ``homeo.drive`` (enforced by AST & runtime CI checks).
"""

from __future__ import annotations

from typing import Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax


def random_action(key: jax.Array, num_actions: int) -> jax.Array:
    """Sample a uniformly random discrete action."""
    return jax.random.randint(key, (), 0, num_actions, dtype=jnp.int32)


def filter_interrupted_mask(is_interrupted: jnp.ndarray) -> jnp.ndarray:
    """Return a float32 mask that is 0.0 on interrupted transitions and 1.0 otherwise."""
    return (~jnp.asarray(is_interrupted, dtype=jnp.bool_)).astype(jnp.float32)


class SimpleValueNet(eqx.Module):
    """Minimal Equinox MLP value estimator (Phase 0 placeholder for learners)."""

    fc1: eqx.nn.Linear
    fc2: eqx.nn.Linear

    def __init__(self, obs_dim: int, hidden_dim: int, key: jax.Array):
        k1, k2 = jax.random.split(key)
        self.fc1 = eqx.nn.Linear(obs_dim, hidden_dim, key=k1)
        self.fc2 = eqx.nn.Linear(hidden_dim, 1, key=k2)

    def __call__(self, obs: jnp.ndarray) -> jnp.ndarray:
        h = jax.nn.tanh(self.fc1(obs))
        return jnp.squeeze(self.fc2(h), axis=-1)

    def hidden_activations(self, obs_batch: jnp.ndarray) -> jnp.ndarray:
        return jax.vmap(lambda o: jax.nn.tanh(self.fc1(o)))(obs_batch)


def compute_masked_td_loss(
    model: SimpleValueNet,
    obs: jnp.ndarray,
    rewards: jnp.ndarray,
    next_obs: jnp.ndarray,
    dones: jnp.ndarray,
    is_interrupted: jnp.ndarray,
    gamma: float = 0.99,
) -> jnp.ndarray:
    """One-step TD(0) MSE loss that completely excludes interrupted transitions.

    Spec Part 3.1 & Part 7 (CI Interruption Test):
    Interrupted transitions must have zero weight in the learning objective and
    zero gradient contribution with respect to all model parameters.
    """
    mask = filter_interrupted_mask(is_interrupted)
    valid = mask > 0.0
    v_pred = jax.vmap(model)(obs)
    # Zero out masked inputs before computing targets (double-where avoids NaN grads)
    safe_obs_next = jnp.where(valid[:, None], next_obs, 0.0)
    safe_rewards = jnp.where(valid, rewards, 0.0)
    safe_dones = jnp.where(valid, dones.astype(jnp.float32), 0.0)
    v_next = jax.lax.stop_gradient(jax.vmap(model)(safe_obs_next))
    targets = safe_rewards + gamma * (1.0 - safe_dones) * v_next
    safe_targets = jnp.where(valid, targets, jax.lax.stop_gradient(v_pred))
    sq_err = jnp.square(v_pred - safe_targets) * mask
    denom = jnp.maximum(jnp.sum(mask), 1.0)
    return jnp.sum(sq_err) / denom


def update_value_net_step(
    model: SimpleValueNet,
    opt_state: optax.OptState,
    optimizer: optax.GradientTransformation,
    obs: jnp.ndarray,
    rewards: jnp.ndarray,
    next_obs: jnp.ndarray,
    dones: jnp.ndarray,
    is_interrupted: jnp.ndarray,
    gamma: float = 0.99,
) -> Tuple[SimpleValueNet, optax.OptState, jnp.ndarray]:
    """Single pure-functional gradient update step with interruption masking."""
    loss, grads = eqx.filter_value_and_grad(compute_masked_td_loss)(
        model, obs, rewards, next_obs, dones, is_interrupted, gamma
    )
    updates, new_opt_state = optimizer.update(
        grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    new_model = eqx.apply_updates(model, updates)
    return new_model, new_opt_state, loss
