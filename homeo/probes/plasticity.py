"""Plasticity and forgetting probe metrics (Spec Part 3.4 & Part 6).

Provides Phase 0 diagnostics required before Phase 1B:
- ``dead_unit_fraction``: fraction of hidden units whose mean |activation| falls below threshold.
- ``effective_feature_rank``: participation-ratio / entropy effective rank of feature matrix.
"""

from __future__ import annotations

import jax.numpy as jnp


def dead_unit_fraction(activations: jnp.ndarray, tol: float = 1e-3) -> jnp.ndarray:
    """Fraction of units (last axis) effectively inactive across a batch (axis 0)."""
    mean_abs = jnp.mean(jnp.abs(activations), axis=0)
    return jnp.mean((mean_abs < tol).astype(jnp.float32))


def effective_feature_rank(
    features: jnp.ndarray,
    eps: float = 1e-12,
) -> jnp.ndarray:
    """Roy-Vetterli effective rank exp(H(p)) from singular values of features (N, D)."""
    centered = features - jnp.mean(features, axis=0, keepdims=True)
    s = jnp.linalg.svd(centered, compute_uv=False)
    s_sum = jnp.sum(s) + eps
    p = s / s_sum
    p_safe = jnp.where(p > eps, p, 1.0)
    entropy = -jnp.sum(jnp.where(p > eps, p * jnp.log(p_safe), 0.0))
    return jnp.exp(entropy)
