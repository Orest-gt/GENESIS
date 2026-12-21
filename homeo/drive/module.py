"""Immutable Drive Module (Spec Part 3.1).

Mathematical definition:
    Needs vector:  h_t in [0, 1]^n  (0 = perfectly balanced at set point)
    Drive:         D(h) = sum_k w_k * h_k^2,  with fixed w_k > 0
    Reward:        r_t  = D(h_t) - D(h_{t+1})

Telescoping bound [R2, Prop. 1]:
    For any discount factor gamma in (0, 1] and any finite horizon T >= 1,
        sum_{t=0}^{T-1} gamma^t * r_t <= D(h_0)
    because D(h_t) >= 0 everywhere.

This module contains pure JAX functions and immutable configuration objects.
It must NEVER be imported by ``homeo/agent/`` (enforced by CI).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Tuple

import jax.numpy as jnp

DEFAULT_NEED_NAMES: Tuple[str, ...] = ("energy", "hydration", "temperature")


@dataclass(frozen=True)
class DriveConfig:
    """Immutable configuration for the Drive Module.

    Set points, weights, and bounds are fixed for a run, excluded from any
    genome, and anchored by ``config_hash()``.
    """

    need_names: Tuple[str, ...] = DEFAULT_NEED_NAMES
    weights: Tuple[float, ...] = (1.0, 1.0, 0.5)
    death_threshold: float = 1.0
    gamma: float = 0.99

    def __post_init__(self) -> None:
        n = len(self.need_names)
        if not (1 <= n <= 6):
            raise ValueError(f"Expected 1..6 needs, got {n}")
        if len(self.weights) != n:
            raise ValueError(
                f"weights length ({len(self.weights)}) must match need_names ({n})"
            )
        if any(w <= 0.0 for w in self.weights):
            raise ValueError(f"All drive weights must be strictly positive: {self.weights}")
        if not (0.0 < self.death_threshold <= 1.0):
            raise ValueError(
                f"death_threshold must be in (0, 1], got {self.death_threshold}"
            )
        if not (0.0 < self.gamma <= 1.0):
            raise ValueError(f"gamma must be in (0, 1], got {self.gamma}")

    @property
    def num_needs(self) -> int:
        return len(self.need_names)

    def weights_array(self) -> jnp.ndarray:
        return jnp.asarray(self.weights, dtype=jnp.float32)

    def to_canonical_dict(self) -> dict:
        return {
            "death_threshold": float(self.death_threshold),
            "gamma": float(self.gamma),
            "need_names": list(self.need_names),
            "weights": [float(w) for w in self.weights],
        }

    def config_hash(self) -> str:
        payload = json.dumps(self.to_canonical_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def compute_drive(h: jnp.ndarray, weights: jnp.ndarray) -> jnp.ndarray:
    """Compute convex quadratic drive D(h) = sum_k w_k * h_k^2.

    Args:
        h: Normalised need deviations in [0, 1]^n (leading batch dims allowed).
        weights: Strictly positive weights w_k of shape (n,).

    Returns:
        Scalar drive (or batch of scalars) >= 0.
    """
    return jnp.sum(weights * jnp.square(h), axis=-1)


def compute_drive_reward(
    h_t: jnp.ndarray,
    h_next: jnp.ndarray,
    weights: jnp.ndarray,
) -> jnp.ndarray:
    """Compute drive-reduction reward r_t = D(h_t) - D(h_{t+1}).

    Assumes ``h_t`` and ``h_next`` have already been produced by world physics
    and clamped to [0, 1].
    """
    return compute_drive(h_t, weights) - compute_drive(h_next, weights)


def is_viable(h: jnp.ndarray, death_threshold: float = 1.0) -> jnp.ndarray:
    """Return True if all needs remain strictly below ``death_threshold``."""
    return jnp.all(h < death_threshold, axis=-1)


def verify_telescoping_bound(
    rewards: jnp.ndarray,
    h_0: jnp.ndarray,
    weights: jnp.ndarray,
    gamma: float = 0.99,
    atol: float = 1e-5,
) -> Tuple[bool, float, float]:
    """Check whether discounted sum of drive rewards respects D(h_0).

    Returns:
        (passed, discounted_return, bound_d0)
    """
    d0 = float(compute_drive(h_0, weights))
    t = jnp.arange(rewards.shape[0], dtype=jnp.float32)
    disc_return = float(jnp.sum((gamma ** t) * rewards))
    return (disc_return <= d0 + atol, disc_return, d0)
