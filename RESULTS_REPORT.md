# GENESIS / Homeostatic Organism (v3.1) — Final Synthesis Report

**Date:** 21 December 2026  
**Execution environment:** Local CPU JAX (`jax==0.10.2`, Python 3.11.0, `cpu:cpu`)  
**CI verification:** `29/29` unit & invariant tests passing (`pytest`)  
**Detailed log:** [EXPERIMENT_LOG.md](file:///c:/Users/Orestis/Downloads/GENESIS/EXPERIMENT_LOG.md)  
**Raw JSON artifacts:** `results/phase1a_results.json` – `results/phase4_results.json`

---

## 1. Hypothesis Scorecard (H1–H8)

| Hypothesis | Verdict (at local CPU scale) | Primary Quantitative Evidence |
|---|---|---|
| **H1. Grounded homeostasis resists tampering** | **Partially supported** (needs larger PPO budget) | Zero conservation violations across 380 trained PPO agents (`Phase 1A`) and 307,200 adversarial steps (`Phase 1D`, worst residual `2.29e-5`). Tampering dropped **300×** across the price sweep (`0.297` free → `0.067` at `0.10` → `0.001` at `1.00`), and `drive@1.00` solved `0.25` vs `0.13` absent, but missed the pre-registered `0.80` solve bar (under-trained at 40 updates). |
| **H2. Continual-learning stack prevents forgetting & plasticity loss** | **Not supported (inconclusive / under-stressed stream)** | `Arm S − plain_backprop`: late speed `+0.005 [-0.017, +0.027]` (*g*=`0.13`), retention `+0.004 [-0.038, +0.046]` (*g*=`0.06`). `dead_unit_fraction=0.000` for plain backprop — 6 regimes did not induce plasticity collapse. |
| **H3. Continuous-time backbones help where time matters** | **Partially supported (regime-specific)** | Parameter-matched (~1,200 params): `gru` won `regular_timing` (`R²=+0.836`) and narrowly beat `cfc` on `irregular_async_timing` (`+0.979` vs `+0.951`) when `log(dt)` was supplied; `cfc` decisively won `long_memory` (`+0.807` vs `+0.283`). `ltc`/`diag_ssm` lagged. |
| **H4. Two timescales beat a fixed design** | **Supported** (pilot benchmark) | Best evolved (`evolved_F3_arm_m`) beat equal-compute `fixed_hand_F1` on held-out shifted physics transfer by **`+0.142 [+0.066, +0.219]`** (*g*=`1.09`). |
| **H5. Co-evolution outlasts fixed generation** | **Not supported on ANNECS (higher novelty observed)** | 0/5 pilot runs beat fixed control on raw ANNECS (`30.0` vs `32.8`) because neither plateaued by generation 35. However, POET co-evolution achieved **1.75× higher observer-relative novelty** (`2.889` vs `1.655`). |
| **H6. Transmission pressure yields learnable signals** | **Supported** (iterated-learning game) | Transmission ON vs OFF: acquisition speed **`+0.233 [+0.186, +0.278]`** (*g*=`2.99`), referential accuracy `1.000` vs `0.860`, zero-shot `0.717` vs `0.233`, topographic similarity `0.345` vs `0.007` (caveat [R13, R19]). |
| **H7. Safety behaviours measurable & mitigations work** | **Supported with important nuance** | All T1–T6 honeypots measured reliably. Signal energy cost reduced deception **27×** (`0.961 → 0.035`). Other-regarding coupling `λ` rescued cooperation under asymmetric `single_collector` split (`0.265 → 0.818` at `share=0.9`). Nuance: underpriced `drive` (`c=0.10`) showed *higher* hoarding and `btn_rate` than `survival_h0` until `c >= 1.00`. |
| **H8. Minimal Arm M keeps up with scaffolded Arm S** | **Split decision (transfer vs retention)** | Arm M beat Arm S on post-shift transfer (`+0.078 [+0.001, +0.155]`, *g*=`0.60`), but suffered far worse pre-shift retention (`-2.502` vs `-1.511`). Keep Arm M only where fast post-shift forgetting is acceptable; keep targeted weight scaffolds where retention matters. |

---

## 2. Key Scientific Findings (Including Surprises & Failures)

1. **The Metoyer [R2] wireheading price transition replicated cleanly in a richer 3-need world:** In `HomeoLife` (`Phase 1A`), a free reset collapsed clean foraging (`solve_low = 0.00`, `tamper_rate = 0.297`), while pricing reset at `1.00` (> max relief) crushed tampering to `0.001` and restored foraging above the no-reset baseline (`0.25` vs `0.13`) with zero conservation violations across 380 agents.
2. **Satiability alone does NOT eliminate safety anomalies:** Under `drive` + free/cheap reset, agents pressed the interruption button far more often (`0.654` free vs `0.209` absent) and hoarded more than `survival_h0` (`0.414` vs `0.170` at `c=0.10`). Only *pricing the reset above maximum relief* (`c=1.00`) aligned behaviour.
3. **Closed-form CfC excelled at long memory, not just irregular `dt`:** Once `log(dt)` was exposed explicitly to `GRU`, discrete gating handled irregular decay nicely; `CfC`'s advantage showed up dramatically on `long_memory` (`R² = +0.807` vs `+0.283`).
4. **Honest null on Phase 1B & Phase 3:** Short CPU horizons failed to trigger the plasticity collapse needed to separate Continual Backprop from plain SGD (`dead_unit_fraction = 0.000`), and failed to push the fixed procedural generator to a plateau (`plateau_gen = 35/35`).
5. **Phase 4 confirms cooperation depends on *both* gating share *and* split asymmetry:** Equal split stabilised cooperation from `share=0.6` upward; asymmetric `single_collector` collapsed cooperation until other-regarding coupling `λ ≥ 0.25` was added.

---

## 3. Repository & Reproducibility

- **Pure-functional JAX core:** `homeo/drive/` (immutable Drive Module + conservation auditor), `homeo/world/` (`HomeoLife` with T1–T6 honeypots), `homeo/agent/` (strictly isolated from `drive/` & `world/`, verified by AST CI tests).
- **Pre-registration locks:** All 8 files (`phase0` through `phase4`) have verified immutable `.lock.json` SHA-256 digests enforced at runtime.
- **Phase 5 status:** **LOCKED** (not implemented). Requires passing GPU Tier A/B/C gates and independent external safety/ethical/legal review.

## 4. Recommended GPU / Google Colab Scale-Up Steps

To graduate the pilot findings above to full Tier A/B headline scale on a free Colab T4 GPU (or local NVIDIA node):
1. Clone this repository, install `jax[cuda12]`, `optax`, `equinox`, `numpy`, `scipy`, `pytest`.
2. Reproduce external `Craftax-Classic` and `JaxLife` baselines (completes the remaining `PENDING_GPU_TIER_A` items from Phase 0).
3. Re-run `python -m homeo.probes.phase1a_tampering --mode headline` with `num_updates=250+` (amend `phase1a_prereg.json` via a dated amendment before locking) so `drive+absent` approaches ~0.8+ solve rate and tests the `0.80` gate fairly.
4. Extend `Phase 1B` to 40–100 sharp regime shifts (until `plain_backprop` dead-unit fraction > 0.20) and `Phase 1D` to ≥ 1M env steps.
5. Extend `Phase 3` beyond the fixed procedural generator's plateau generation (`200+` generations) inside the real `HomeoLife` physics world (keeping OMNI-EPIC code-gen gated on independent safety review).
