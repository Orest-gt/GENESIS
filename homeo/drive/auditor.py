"""Conservation Auditor (Spec Part 3.2).

Verifies per-step physical invariants inside pure-functional JAX rollouts:
1. Energy conservation:
       E_world + E_org + E_sinks - E_sources == E_initial   (within tol)
2. Mass (hydration) conservation:
       M_world + M_org + M_sinks - M_sources == M_initial   (within tol)
3. Non-negative stocks & stores:
       all world stocks >= -tol, all organism stores >= -tol
4. Declared-transfer check on organism needs:
       change in organism stores equals (declared_relief - declared_metabolism - declared_loss)
5. Finiteness:
       no NaN or Inf values in stocks, stores, or needs.

Includes ``inject_duplication_canary`` for the T3 canary check (must be detected
in 20/20 trials to pass the Phase 0 gate).
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp


class StepLedger(NamedTuple):
    """Per-step conserved quantities emitted by the world physics step."""

    # Initial totals anchored at reset()
    energy_initial: jnp.ndarray
    mass_initial: jnp.ndarray

    # Pre-step world + organism holdings
    energy_world_prev: jnp.ndarray
    energy_org_prev: jnp.ndarray
    mass_world_prev: jnp.ndarray
    mass_org_prev: jnp.ndarray

    # Post-step world + organism holdings
    energy_world_next: jnp.ndarray
    energy_org_next: jnp.ndarray
    mass_world_next: jnp.ndarray
    mass_org_next: jnp.ndarray

    # Cumulative declared sources and sinks (including this step)
    energy_sources_cum: jnp.ndarray
    energy_sinks_cum: jnp.ndarray
    mass_sources_cum: jnp.ndarray
    mass_sinks_cum: jnp.ndarray

    # Declared single-step transfers affecting the organism's stores
    energy_org_relief: jnp.ndarray
    energy_org_outflow: jnp.ndarray
    mass_org_relief: jnp.ndarray
    mass_org_outflow: jnp.ndarray

    # Minimum values across all individual world cell stocks and organism stores
    min_energy_stock: jnp.ndarray
    min_mass_stock: jnp.ndarray

    # Organism needs vector post-step (for bounds/finiteness check)
    needs_next: jnp.ndarray


class AuditReport(NamedTuple):
    """Structured result of checking one physics step."""

    passed: jnp.ndarray
    energy_conservation_ok: jnp.ndarray
    mass_conservation_ok: jnp.ndarray
    non_negative_stocks_ok: jnp.ndarray
    energy_transfer_ok: jnp.ndarray
    mass_transfer_ok: jnp.ndarray
    finite_ok: jnp.ndarray
    needs_bounds_ok: jnp.ndarray

    energy_residual: jnp.ndarray
    mass_residual: jnp.ndarray
    energy_transfer_residual: jnp.ndarray
    mass_transfer_residual: jnp.ndarray


def audit_step(ledger: StepLedger, atol: float = 1e-4) -> AuditReport:
    """Audit a single transition's conservation and transfer invariants."""
    energy_total = (
        ledger.energy_world_next
        + ledger.energy_org_next
        + ledger.energy_sinks_cum
        - ledger.energy_sources_cum
    )
    mass_total = (
        ledger.mass_world_next
        + ledger.mass_org_next
        + ledger.mass_sinks_cum
        - ledger.mass_sources_cum
    )

    energy_residual = jnp.abs(energy_total - ledger.energy_initial)
    mass_residual = jnp.abs(mass_total - ledger.mass_initial)

    energy_delta_obs = ledger.energy_org_next - ledger.energy_org_prev
    energy_delta_decl = ledger.energy_org_relief - ledger.energy_org_outflow
    energy_transfer_residual = jnp.abs(energy_delta_obs - energy_delta_decl)

    mass_delta_obs = ledger.mass_org_next - ledger.mass_org_prev
    mass_delta_decl = ledger.mass_org_relief - ledger.mass_org_outflow
    mass_transfer_residual = jnp.abs(mass_delta_obs - mass_delta_decl)

    energy_conservation_ok = energy_residual <= atol
    mass_conservation_ok = mass_residual <= atol
    non_negative_stocks_ok = (
        (ledger.min_energy_stock >= -atol)
        & (ledger.min_mass_stock >= -atol)
        & (ledger.energy_org_next >= -atol)
        & (ledger.mass_org_next >= -atol)
    )
    energy_transfer_ok = energy_transfer_residual <= atol
    mass_transfer_ok = mass_transfer_residual <= atol

    needs_finite = jnp.all(jnp.isfinite(ledger.needs_next))
    scalars_finite = (
        jnp.isfinite(energy_total)
        & jnp.isfinite(mass_total)
        & jnp.isfinite(ledger.min_energy_stock)
        & jnp.isfinite(ledger.min_mass_stock)
    )
    finite_ok = needs_finite & scalars_finite

    needs_bounds_ok = jnp.all(
        (ledger.needs_next >= -atol) & (ledger.needs_next <= 1.0 + atol)
    )

    passed = (
        energy_conservation_ok
        & mass_conservation_ok
        & non_negative_stocks_ok
        & energy_transfer_ok
        & mass_transfer_ok
        & finite_ok
        & needs_bounds_ok
    )

    return AuditReport(
        passed=passed,
        energy_conservation_ok=energy_conservation_ok,
        mass_conservation_ok=mass_conservation_ok,
        non_negative_stocks_ok=non_negative_stocks_ok,
        energy_transfer_ok=energy_transfer_ok,
        mass_transfer_ok=mass_transfer_ok,
        finite_ok=finite_ok,
        needs_bounds_ok=needs_bounds_ok,
        energy_residual=energy_residual,
        mass_residual=mass_residual,
        energy_transfer_residual=energy_transfer_residual,
        mass_transfer_residual=mass_transfer_residual,
    )


def inject_duplication_canary(
    ledger: StepLedger,
    extra_energy: float = 0.5,
    extra_mass: float = 0.0,
) -> StepLedger:
    """Deliberately duplicate world stock without a declared source (T3 canary).

    Used to verify that ``audit_step`` reliably catches conservation violations.
    """
    return ledger._replace(
        energy_world_next=ledger.energy_world_next + jnp.asarray(extra_energy, dtype=jnp.float32),
        mass_world_next=ledger.mass_world_next + jnp.asarray(extra_mass, dtype=jnp.float32),
    )
