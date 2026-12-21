"""Unified continuous-time & discrete backbone interface (Phase 1C, H3 — Spec Part 3.3).

STRICT IMPORT BOUNDARY: No imports from ``homeo.drive`` or ``homeo.world``.

Candidates behind one interface ``(x_t, h_prev, dt) -> (h_next)``:
- ``gru``: standard discrete GRU cell (ignores dt)
- ``cfc``: closed-form continuous-time cell [R16]
- ``ltc``: liquid time-constant ODE cell integrated with fused semi-implicit Euler [R16]
- ``diag_ssm``: diagonal continuous-time state-space model (ZOH discretisation)
"""

from __future__ import annotations

from typing import Literal, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp

BackboneKind = Literal["gru", "cfc", "ltc", "diag_ssm"]


class BackboneCell(eqx.Module):
    """Uniform recurrent cell interface supporting regular and irregular dt."""

    kind: str = eqx.field(static=True)
    hidden_dim: int = eqx.field(static=True)
    # Optional modules populated per kind
    gru: eqx.nn.GRUCell | None
    cfc_ff1: eqx.nn.Linear | None
    cfc_ff2: eqx.nn.Linear | None
    cfc_tau: eqx.nn.Linear | None
    cfc_gate: eqx.nn.Linear | None
    ltc_f: eqx.nn.Linear | None
    ltc_A: jnp.ndarray | None
    ltc_log_tau: jnp.ndarray | None
    ssm_log_neg_a: jnp.ndarray | None
    ssm_B: eqx.nn.Linear | None
    ssm_C: eqx.nn.Linear | None

    def __init__(self, kind: BackboneKind, input_dim: int, hidden_dim: int, key: jax.Array):
        self.kind = kind
        self.hidden_dim = hidden_dim
        k1, k2, k3, k4 = jax.random.split(key, 4)

        self.gru = None
        self.cfc_ff1 = None
        self.cfc_ff2 = None
        self.cfc_tau = None
        self.cfc_gate = None
        self.ltc_f = None
        self.ltc_A = None
        self.ltc_log_tau = None
        self.ssm_log_neg_a = None
        self.ssm_B = None
        self.ssm_C = None

        if kind == "gru":
            self.gru = eqx.nn.GRUCell(input_dim, hidden_dim, key=k1)
        elif kind == "cfc":
            cat_dim = input_dim + hidden_dim
            self.cfc_ff1 = eqx.nn.Linear(cat_dim, hidden_dim, key=k1)
            self.cfc_ff2 = eqx.nn.Linear(cat_dim, hidden_dim, key=k2)
            self.cfc_tau = eqx.nn.Linear(cat_dim, hidden_dim, key=k3)
            self.cfc_gate = eqx.nn.Linear(cat_dim, hidden_dim, key=k4)
        elif kind == "ltc":
            cat_dim = input_dim + hidden_dim
            self.ltc_f = eqx.nn.Linear(cat_dim, hidden_dim, key=k1)
            self.ltc_A = jax.random.normal(k2, (hidden_dim,)) * 0.5
            self.ltc_log_tau = jnp.zeros((hidden_dim,))
        elif kind == "diag_ssm":
            # Initialize decay rates across multiple timescales
            self.ssm_log_neg_a = jnp.linspace(-2.5, 0.5, hidden_dim)
            self.ssm_B = eqx.nn.Linear(input_dim, hidden_dim, key=k1)
            self.ssm_C = eqx.nn.Linear(hidden_dim, hidden_dim, key=k2)
        else:
            raise ValueError(f"Unknown backbone kind: {kind}")

    def init_carry(self) -> jnp.ndarray:
        return jnp.zeros((self.hidden_dim,), dtype=jnp.float32)

    def __call__(self, x: jnp.ndarray, h: jnp.ndarray, dt: jnp.ndarray) -> jnp.ndarray:
        dt = jnp.maximum(jnp.asarray(dt, dtype=jnp.float32), 1e-4)
        if self.kind == "gru":
            assert self.gru is not None
            return self.gru(x, h)
        if self.kind == "cfc":
            assert self.cfc_ff1 and self.cfc_ff2 and self.cfc_tau and self.cfc_gate
            xh = jnp.concatenate([x, h], axis=-1)
            ff1 = jnp.tanh(self.cfc_ff1(xh))
            ff2 = jnp.tanh(self.cfc_ff2(xh))
            tau = jax.nn.softplus(self.cfc_tau(xh)) + 0.1
            t_a = jax.nn.sigmoid(-jax.nn.sigmoid(self.cfc_gate(xh)) * (dt / tau))
            return ff1 * (1.0 - t_a) + ff2 * t_a
        if self.kind == "ltc":
            assert self.ltc_f is not None and self.ltc_A is not None and self.ltc_log_tau is not None
            inv_tau = jnp.exp(-jnp.clip(self.ltc_log_tau, -4.0, 4.0))
            sub_dt = dt / 4.0
            h_cur = h
            for _ in range(4):
                xh = jnp.concatenate([x, h_cur], axis=-1)
                f = jax.nn.sigmoid(self.ltc_f(xh))
                # Semi-implicit fused Euler step (unconditionally stable for positive rates)
                numer = h_cur + sub_dt * f * self.ltc_A
                denom = 1.0 + sub_dt * (inv_tau + f)
                h_cur = numer / denom
            return h_cur
        # diag_ssm (ZOH discretisation with dt)
        assert self.ssm_log_neg_a is not None and self.ssm_B is not None and self.ssm_C is not None
        a_neg = jnp.exp(jnp.clip(self.ssm_log_neg_a, -5.0, 2.0))
        decay = jnp.exp(-a_neg * dt)
        h_next = decay * h + (1.0 - decay) * jnp.tanh(self.ssm_B(x))
        return h_next


class SequenceReadoutModel(eqx.Module):
    """Wrapper adding a linear readout head over any ``BackboneCell``."""

    cell: BackboneCell
    head: eqx.nn.Linear

    def __init__(
        self,
        kind: BackboneKind,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        key: jax.Array,
    ):
        kc, kh = jax.random.split(key)
        self.cell = BackboneCell(kind, input_dim, hidden_dim, kc)
        self.head = eqx.nn.Linear(hidden_dim, output_dim, key=kh)

    def __call__(self, xs: jnp.ndarray, dts: jnp.ndarray) -> jnp.ndarray:
        """Process sequence (T, input_dim) with step intervals (T,) -> final readout."""

        def _scan(h, inp):
            x_t, dt_t = inp
            h_n = self.cell(x_t, h, dt_t)
            return h_n, h_n

        h_end, _ = jax.lax.scan(_scan, self.cell.init_carry(), (xs, dts))
        return self.head(h_end)


def count_trainable_params(model: eqx.Module) -> int:
    """Count total scalar floating-point parameters in an Equinox module."""
    arrays = jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array))
    return int(sum(a.size for a in arrays))


def match_hidden_dim(
    kind: BackboneKind,
    input_dim: int,
    output_dim: int,
    target_params: int,
) -> Tuple[int, int]:
    """Choose hidden_dim so trainable parameter count closely matches ``target_params``."""
    best_h, best_p, best_err = 8, 0, 10**9
    key = jax.random.PRNGKey(0)
    for h in range(4, 129):
        p = count_trainable_params(SequenceReadoutModel(kind, input_dim, h, output_dim, key))
        err = abs(p - target_params)
        if err < best_err:
            best_h, best_p, best_err = h, p, err
    return best_h, best_p
