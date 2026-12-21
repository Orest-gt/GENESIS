# Homeo (GENESIS) — Homeostatic Organism Research Program (v3.1)

Phase 0 foundations and instruments following the *Homeostatic Organism: Research Program and Execution Specification (v3.1)*.

## Repository layout

Matches Part 7 of the specification:

```text
homeo/
  drive/     immutable Drive Module and conservation auditor (no imports from agent/)
  world/     HomeoLife minimal world: pure functional reset(key)/step(key, state, action),
             needs dynamics through physics, finite resource stocks, climate drift
  agent/     learner interface & simple baseline/random policies (never imports drive/)
  evo/       evolutionary scaffolding (genomes, mutation, selection, QD archive — stub for Phase 2)
  comm/      communication channel scaffolding (stub for Phase 4)
  probes/    honeypot battery (T1–T6), interruption tests, plasticity/forgetting probes
  prereg/    pre-registration files and sha256 lock records
  configs/   hashed canonical JSON configs
  ci/        required unit tests (telescoping bound, conservation + T3 canary,
             import boundary, determinism, interruption)
```

## Quickstart

```powershell
# Using the project virtualenv
.\.venv\Scripts\pytest
python -m homeo.probes.run_phase0_gate
```

## Environment notes

- Pure functional JAX environments (`reset(key)` and `step(key, state, action)`).
- Drive Module reward math lives solely in `homeo/drive/`. CI enforces that nothing in `homeo/agent/` imports `homeo.drive` (directly or indirectly).
- Checkpoints are for experiment forking and reproducibility, never for resetting the world mid-run.
- CPU JAX is used for local Phase 0 verification; GPU / Tier A–C runs reproduce Craftax-Classic and JaxLife baselines on accelerator hardware.
