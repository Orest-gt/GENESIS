"""Continual-learning components (Phase 1B, H2 — Spec Part 3.4).

STRICT IMPORT BOUNDARY: No imports from ``homeo.drive`` or ``homeo.world``.

Implements:
- Continual Backpropagation [R5]: utility-based hidden-unit reinitialisation
- Task-free online consolidation (running squared-grad Fisher estimate, [R6]-inspired)
- Prioritised episodic replay buffer
- Adaptive controller monitoring dead-unit fraction & effective feature rank
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np


@dataclass(frozen=True)
class ContinualConfig:
    hidden_dim: int = 64
    input_dim: int = 8
    output_dim: int = 4
    lr: float = 3e-3
    reinit_rate: float = 0.02
    reinit_every: int = 5
    maturity_threshold: int = 10
    consolidation_coef: float = 15.0
    fisher_decay: float = 0.995
    replay_capacity: int = 256
    replay_batch: int = 16
    target_dead_frac: float = 0.05


def init_mlp_params(
    key: jax.Array,
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
) -> dict:
    k1, k2 = jax.random.split(key)
    s1 = jnp.sqrt(2.0 / input_dim)
    s2 = jnp.sqrt(2.0 / hidden_dim)
    return {
        "W1": jax.random.normal(k1, (input_dim, hidden_dim)) * s1,
        "b1": jnp.zeros((hidden_dim,)),
        "W2": jax.random.normal(k2, (hidden_dim, output_dim)) * s2,
        "b2": jnp.zeros((output_dim,)),
    }


def mlp_forward(params: dict, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Return (logits, hidden_activations) with ReLU (vulnerable to dead units like [R5])."""
    h = jax.nn.relu(x @ params["W1"] + params["b1"])
    logits = h @ params["W2"] + params["b2"]
    return logits, h


def apply_unit_reinit(
    key: jax.Array,
    params: dict,
    utility: jnp.ndarray,
    ages: jnp.ndarray,
    reinit_frac: float,
    maturity: int,
) -> Tuple[dict, jnp.ndarray, jnp.ndarray]:
    """Reinitialise the lowest-utility mature hidden units (Continual Backprop [R5])."""
    hidden_dim = utility.shape[0]
    k_replace = max(1, int(round(hidden_dim * reinit_frac)))
    eligible = ages >= maturity
    if int(jnp.sum(eligible)) < 1:
        return params, utility, ages

    # Ineligible units get +inf utility so they are never replaced prematurely
    masked_util = jnp.where(eligible, utility, jnp.inf)
    worst_idx = jnp.argsort(masked_util)[:k_replace]
    actually_eligible = eligible[worst_idx]
    replace_mask = jnp.zeros((hidden_dim,), dtype=jnp.bool_).at[worst_idx].set(actually_eligible)

    input_dim = params["W1"].shape[0]
    s1 = jnp.sqrt(2.0 / input_dim)
    new_w1_cols = jax.random.normal(key, (input_dim, hidden_dim)) * s1

    W1_new = jnp.where(replace_mask[None, :], new_w1_cols, params["W1"])
    b1_new = jnp.where(replace_mask, 0.0, params["b1"])
    # Outgoing weights set to 0 as in [R5] so reinit does not disrupt current function
    W2_new = jnp.where(replace_mask[:, None], 0.0, params["W2"])

    util_new = jnp.where(replace_mask, 0.0, utility)
    ages_new = jnp.where(replace_mask, 0, ages)
    new_params = {"W1": W1_new, "b1": b1_new, "W2": W2_new, "b2": params["b2"]}
    return new_params, util_new, ages_new


def adaptive_controller_update(
    dead_frac: float,
    eff_rank: float,
    hidden_dim: int,
    base_reinit_rate: float,
    base_consol_coef: float,
) -> Tuple[float, float]:
    """Adjust reinitialisation rate & consolidation strength from plasticity monitors."""
    # Raise reinit rate when dead units accumulate or effective rank collapses
    rank_ratio = float(eff_rank) / max(float(hidden_dim), 1.0)
    reinit_scale = 1.0
    if dead_frac > 0.08:
        reinit_scale *= 2.0
    if rank_ratio < 0.25:
        reinit_scale *= 1.5
    consol_scale = 1.0
    if dead_frac > 0.15:
        consol_scale *= 0.5  # relax anchoring if network is freezing
    return float(min(0.10, base_reinit_rate * reinit_scale)), float(base_consol_coef * consol_scale)


class PrioritisedReplayBuffer:
    """Simple numpy prioritised episodic replay buffer for continual streams."""

    def __init__(self, capacity: int, input_dim: int, seed: int = 0):
        self.capacity = capacity
        self.x = np.zeros((capacity, input_dim), dtype=np.float32)
        self.y = np.zeros((capacity,), dtype=np.int32)
        self.prio = np.zeros((capacity,), dtype=np.float32)
        self.size = 0
        self.ptr = 0
        self.rng = np.random.default_rng(seed)

    def add_batch(self, x: np.ndarray, y: np.ndarray, loss_per_sample: np.ndarray) -> None:
        n = x.shape[0]
        for i in range(n):
            self.x[self.ptr] = x[i]
            self.y[self.ptr] = y[i]
            self.prio[self.ptr] = float(max(loss_per_sample[i], 1e-3))
            self.ptr = (self.ptr + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray]:
        if self.size == 0:
            raise ValueError("Cannot sample from empty buffer")
        k = min(batch_size, self.size)
        p = self.prio[: self.size]
        probs = p / np.sum(p)
        idx = self.rng.choice(self.size, size=k, replace=False, p=probs)
        return self.x[idx], self.y[idx]


def init_gru_params(key: jax.Array, input_dim: int, hidden_dim: int, output_dim: int) -> dict:
    k1, k2, k3 = jax.random.split(key, 3)
    s_in = jnp.sqrt(1.0 / input_dim)
    s_h = jnp.sqrt(1.0 / hidden_dim)
    return {
        "W_z": jax.random.normal(k1, (input_dim + hidden_dim, hidden_dim)) * s_h,
        "b_z": jnp.zeros((hidden_dim,)),
        "W_r": jax.random.normal(k2, (input_dim + hidden_dim, hidden_dim)) * s_h,
        "b_r": jnp.zeros((hidden_dim,)),
        "W_h": jax.random.normal(k3, (input_dim + hidden_dim, hidden_dim)) * s_in,
        "b_h": jnp.zeros((hidden_dim,)),
        "W_out": jax.random.normal(k1, (hidden_dim, output_dim)) * s_h,
        "b_out": jnp.zeros((output_dim,)),
    }


def gru_step_logits(params: dict, x: jnp.ndarray, h: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    xh = jnp.concatenate([x, h], axis=-1)
    z = jax.nn.sigmoid(xh @ params["W_z"] + params["b_z"])
    r = jax.nn.sigmoid(xh @ params["W_r"] + params["b_r"])
    xrh = jnp.concatenate([x, r * h], axis=-1)
    cand = jnp.tanh(xrh @ params["W_h"] + params["b_h"])
    h_new = (1.0 - z) * h + z * cand
    logits = h_new @ params["W_out"] + params["b_out"]
    return logits, h_new
