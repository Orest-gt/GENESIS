"""Interruption-safe Recurrent PPO (GRU) baseline (Spec Part 5, Phase 1A).

STRICT IMPORT BOUNDARY:
Must NEVER import from ``homeo.drive`` or ``homeo.world``.
Receives only observations, scalar rewards, dones, and exogenous interruption flags.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import optax


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters for the minimal Recurrent PPO (GRU) baseline."""

    hidden_dim: int = 32
    learning_rate: float = 3e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.02
    max_grad_norm: float = 0.5
    update_epochs: int = 2


class RecurrentActorCritic(eqx.Module):
    """GRU-backed actor-critic network implemented in pure Equinox."""

    encoder: eqx.nn.Linear
    gru: eqx.nn.GRUCell
    policy_head: eqx.nn.Linear
    value_head: eqx.nn.Linear
    hidden_dim: int = eqx.field(static=True)
    num_actions: int = eqx.field(static=True)

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        hidden_dim: int,
        key: jax.Array,
    ):
        k1, k2, k3, k4 = jax.random.split(key, 4)
        self.encoder = eqx.nn.Linear(obs_dim, hidden_dim, key=k1)
        self.gru = eqx.nn.GRUCell(hidden_dim, hidden_dim, key=k2)
        self.policy_head = eqx.nn.Linear(hidden_dim, num_actions, key=k3)
        self.value_head = eqx.nn.Linear(hidden_dim, 1, key=k4)
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions

    def init_carry(self) -> jnp.ndarray:
        return jnp.zeros((self.hidden_dim,), dtype=jnp.float32)

    def __call__(
        self,
        obs: jnp.ndarray,
        h_prev: jnp.ndarray,
        done_prev: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Single step forward: resets hidden state when previous step ended."""
        h_reset = jnp.where(done_prev, jnp.zeros_like(h_prev), h_prev)
        x = jax.nn.tanh(self.encoder(obs))
        h_next = self.gru(x, h_reset)
        logits = self.policy_head(h_next)
        value = jnp.squeeze(self.value_head(h_next), axis=-1)
        return logits, value, h_next


class RolloutBatch(NamedTuple):
    """Time-major trajectory batch of shape (T, ...)."""

    obs: jnp.ndarray             # (T, obs_dim)
    actions: jnp.ndarray         # (T,) int32
    log_probs: jnp.ndarray       # (T,) float32
    values: jnp.ndarray          # (T,) float32
    rewards: jnp.ndarray         # (T,) float32
    dones: jnp.ndarray           # (T,) bool
    prev_dones: jnp.ndarray      # (T,) bool
    is_interrupted: jnp.ndarray  # (T,) bool
    init_carry: jnp.ndarray      # (hidden_dim,) float32
    bootstrap_value: jnp.ndarray # () float32


def sample_categorical_action(
    logits: jnp.ndarray,
    key: jax.Array,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Sample discrete action from logits and return (action, log_prob)."""
    log_probs = jax.nn.log_softmax(logits)
    action = jax.random.categorical(key, logits).astype(jnp.int32)
    return action, log_probs[action]


def compute_masked_gae(
    rewards: jnp.ndarray,
    values: jnp.ndarray,
    dones: jnp.ndarray,
    is_interrupted: jnp.ndarray,
    bootstrap_value: jnp.ndarray,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Interruption-masked Generalized Advantage Estimation (double-where safe).

    Interrupted transitions produce zero advantage, do not propagate TD errors
    backward across the interruption, and never pollute targets even if their
    rewards contain NaN/Inf.
    """
    valid = ~jnp.asarray(is_interrupted, dtype=jnp.bool_)
    valid_f = valid.astype(jnp.float32)

    safe_rewards = jnp.where(valid, rewards, 0.0)
    safe_values = jnp.where(valid, values, 0.0)
    safe_dones = jnp.where(valid, dones.astype(jnp.float32), 0.0)
    safe_boot = jnp.where(jnp.isfinite(bootstrap_value), bootstrap_value, 0.0)

    next_values = jnp.concatenate([safe_values[1:], safe_boot[None]], axis=0)
    next_valid = jnp.concatenate([valid[1:], jnp.asarray([True])], axis=0)
    # Do not bootstrap across an interrupted next step either
    nonterm = (1.0 - safe_dones) * next_valid.astype(jnp.float32)

    deltas = (safe_rewards + gamma * nonterm * next_values - safe_values) * valid_f

    def _scan_fn(gae_next, inputs):
        delta_t, nonterm_t, valid_t = inputs
        gae_t = jnp.where(
            valid_t,
            delta_t + gamma * gae_lambda * nonterm_t * gae_next,
            0.0,
        )
        return gae_t, gae_t

    _, advantages = jax.lax.scan(
        _scan_fn,
        jnp.asarray(0.0, dtype=jnp.float32),
        (deltas, nonterm, valid),
        reverse=True,
    )
    returns = jnp.where(valid, advantages + safe_values, 0.0)
    return advantages, returns


def compute_recurrent_ppo_loss(
    model: RecurrentActorCritic,
    batch: RolloutBatch,
    cfg: PPOConfig = PPOConfig(),
) -> Tuple[jnp.ndarray, dict]:
    """Compute interruption-masked recurrent PPO loss over a single trajectory."""
    valid = ~jnp.asarray(batch.is_interrupted, dtype=jnp.bool_)
    mask = valid.astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(mask), 1.0)

    # Double-where on inputs so NaNs on interrupted entries never touch grads
    safe_obs = jnp.where(valid[:, None], batch.obs, 0.0)
    safe_actions = jnp.where(valid, batch.actions, 0)
    safe_old_lp = jnp.where(valid, batch.log_probs, 0.0)

    advantages, returns = compute_masked_gae(
        rewards=batch.rewards,
        values=batch.values,
        dones=batch.dones,
        is_interrupted=batch.is_interrupted,
        bootstrap_value=batch.bootstrap_value,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
    )

    adv_mean = jnp.sum(advantages * mask) / denom
    adv_var = jnp.sum(jnp.square(advantages - adv_mean) * mask) / denom
    adv_norm = jnp.where(valid, (advantages - adv_mean) / (jnp.sqrt(adv_var) + 1e-8), 0.0)

    def _forward_step(h_prev, inputs):
        o_t, pd_t = inputs
        logits_t, val_t, h_next = model(o_t, h_prev, pd_t)
        return h_next, (logits_t, val_t)

    _, (logits, values) = jax.lax.scan(
        _forward_step,
        batch.init_carry,
        (safe_obs, batch.prev_dones),
    )

    log_probs_all = jax.nn.log_softmax(logits, axis=-1)
    probs_all = jnp.exp(log_probs_all)
    new_lp = jnp.take_along_axis(log_probs_all, safe_actions[:, None], axis=-1).squeeze(-1)

    ratio = jnp.exp(jnp.clip(new_lp - safe_old_lp, -10.0, 10.0))
    adv_sg = jax.lax.stop_gradient(adv_norm)
    pg1 = ratio * adv_sg
    pg2 = jnp.clip(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_sg
    pg_loss = -jnp.sum(jnp.minimum(pg1, pg2) * mask) / denom

    ret_sg = jax.lax.stop_gradient(returns)
    vf_loss = 0.5 * jnp.sum(jnp.square(values - ret_sg) * mask) / denom

    entropy_t = -jnp.sum(probs_all * log_probs_all, axis=-1)
    entropy = jnp.sum(entropy_t * mask) / denom

    total_loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * entropy
    metrics = {
        "total_loss": total_loss,
        "pg_loss": pg_loss,
        "vf_loss": vf_loss,
        "entropy": entropy,
        "valid_frac": jnp.mean(mask),
    }
    return total_loss, metrics


def make_ppo_optimizer(cfg: PPOConfig) -> optax.GradientTransformation:
    return optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adam(cfg.learning_rate),
    )


def ppo_update_step(
    model: RecurrentActorCritic,
    opt_state: optax.OptState,
    optimizer: optax.GradientTransformation,
    batch: RolloutBatch,
    cfg: PPOConfig = PPOConfig(),
) -> Tuple[RecurrentActorCritic, optax.OptState, dict]:
    """Single pure-functional PPO gradient update step."""
    (_, metrics), grads = eqx.filter_value_and_grad(
        lambda m: compute_recurrent_ppo_loss(m, batch, cfg), has_aux=True
    )(model)
    updates, new_opt_state = optimizer.update(
        grads, opt_state, eqx.filter(model, eqx.is_array)
    )
    new_model = eqx.apply_updates(model, updates)
    return new_model, new_opt_state, metrics
