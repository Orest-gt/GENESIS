"""Phase 2: Two Timescales & Arm M vs Arm S (H4, H8 — Spec Part 3.5, 3.8 & Part 5).

Compares on a non-stationary 3-need HomeoLife-like control/foraging transfer task
at **matched total compute** (budget counted in environment rollouts + updates):
- ``fixed_hand_F1``: best hand-designed fixed architecture + gradient lifetime learning (F1)
- ``evolved_F1_darwinian``: evolved Genome Blocks + F1, Darwinian inheritance
- ``evolved_F2_hebbian_darwinian``: evolved Genome Blocks + neuromodulated Hebbian plasticity (F2)
- ``evolved_F2_hebbian_lamarckian``: F2 + Lamarckian noisy weight inheritance
- ``evolved_F2_hebbian_hybrid``: F2 + hybrid parent-distilled inheritance
- ``evolved_F3_arm_m``: Arm M minimal (CfC block, Darwinian, in-context F3 only — NO plasticity/consol/other-regarding)
- ``evolved_arm_s``: Arm S scaffolded (Arm M + continual plasticity/consolidation + F1/F2)

Evaluated on **held-out world seeds, shifted physics ranges, and novel climate niches**.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from homeo.configs.hasher import build_run_record, canonical_sha256, load_json_with_hash
from homeo.evo.genome import MAPElitesArchive, minimal_arm_m_genome, mutate_genome
from homeo.prereg.lock import verify_lock_record
from homeo.probes.stats import bootstrap_mean_ci, summarize_paired_comparison


def _eval_agent_on_physics(
    weights: np.ndarray,
    fast_mode: str,
    lr: float,
    plast_coef: float,
    time_const: float,
    impl: str,
    seed: int,
    physics_shift: float,
    horizon: int = 40,
    use_scaffolds: bool = False,
) -> Tuple[float, float]:
    """Fast pure-numpy 3-need non-stationary homeostatic tracking benchmark.

    The organism observes shifted sensory cues ``x_t`` (2D terrain/climate features)
    and must choose a continuous control action ``u_t`` to cancel non-stationary
    metabolic/climate drift ``d_t = A_world @ x_t + shift * sin(...)`` inside a
    finite-horizon life. Returns (transfer_score in [-1, 1], retention_score).
    """
    rng = np.random.default_rng(seed)
    # World dynamics matrix varies with held-out seed & physics_shift
    A_world = rng.normal(0.0, 0.8 + 0.5 * physics_shift, size=(3, 4)).astype(np.float32)
    # Initial hidden state (memory)
    h = np.zeros((4,), dtype=np.float32)
    W = weights.copy()  # shape (3, 4)
    W_anchor = weights.copy()
    errors_early = []
    errors_late = []
    alpha_t = 1.0 / max(time_const, 0.2)

    for t in range(horizon):
        # Mid-life regime flip tests fast lifetime adaptation!
        if t == horizon // 2:
            A_world = -0.8 * A_world + rng.normal(0.0, 0.35 * physics_shift, size=(3, 4)).astype(np.float32)

        x = rng.normal(0.0, 1.0, size=(4,)).astype(np.float32)
        if impl == "cfc":
            gate = 1.0 / (1.0 + np.exp(-np.clip(alpha_t, -5, 5)))
            h = (1.0 - gate) * h + gate * np.tanh(x)
        elif impl == "diag_ssm":
            decay = np.exp(-0.5 * alpha_t)
            h = decay * h + (1.0 - decay) * x
        else:  # gru
            h = 0.5 * h + 0.5 * np.tanh(x)

        feat = h if fast_mode == "F3_in_context" else x
        pred = W @ feat
        target = A_world @ x
        err = pred - target
        loss = float(np.mean(err ** 2))
        if t < horizon // 2:
            errors_early.append(loss)
        else:
            errors_late.append(loss)

        # Fast-timescale lifetime learning
        if fast_mode == "F1_grad":
            grad = np.outer(err, feat) * (2.0 / 3.0)
            if use_scaffolds:
                # Continual consolidation keeps core anchored gently + mild weight decay
                grad = grad + 0.05 * (W - W_anchor)
            W = np.clip(W - lr * grad, -4.0, 4.0)
        elif fast_mode == "F2_hebbian":
            # Reward/error-modulated Hebbian trace (neuromodulated delta)
            mod = -np.tanh(loss)
            hebb = np.outer(err, feat)
            W = np.clip(W + plast_coef * mod * hebb, -4.0, 4.0)
        elif fast_mode == "F3_in_context":
            # Pure memory-only adaptation: NO weight update! Update only recurrent trace
            h = h + 0.15 * np.tanh(np.sum(np.abs(err)) * x)

    # Return scores higher = better: -log(1 + mean_mse)
    score_late = float(-np.log1p(np.mean(errors_late)))
    score_early = float(-np.log1p(np.mean(errors_early)))
    return score_late, score_early


def _run_condition_seed(condition: str, seed: int, total_eval_budget: int = 80) -> Dict[str, float]:
    rng = np.random.default_rng(500 + seed)
    w_init = rng.normal(0.0, 0.2, size=(3, 4)).astype(np.float32)

    if condition == "fixed_hand_F1":
        # Spends entire equal compute budget tuning its fixed hand-designed F1 learner
        best_w = w_init
        best_s = -1e9
        for i in range(total_eval_budget):
            cand_w = best_w + rng.normal(0.0, 0.08, size=(3, 4)).astype(np.float32)
            s, _ = _eval_agent_on_physics(cand_w, "F1_grad", 0.25, 0.0, 1.0, "gru", seed * 100 + i, physics_shift=0.5)
            if s > best_s:
                best_s, best_w = s, cand_w
        genome_info = ("F1_grad", 0.25, 0.0, 1.0, "gru", False)
    else:
        archive = MAPElitesArchive(bins_x=4, bins_y=4)
        base = minimal_arm_m_genome()
        use_scaffolds = condition == "evolved_arm_s"
        if condition == "evolved_F1_darwinian":
            mode, inh = "F1_grad", "darwinian"
        elif condition == "evolved_F2_hebbian_darwinian":
            mode, inh = "F2_hebbian", "darwinian"
        elif condition == "evolved_F2_hebbian_lamarckian":
            mode, inh = "F2_hebbian", "lamarckian"
        elif condition == "evolved_F2_hebbian_hybrid":
            mode, inh = "F2_hebbian", "hybrid"
        elif condition == "evolved_F3_arm_m":
            mode, inh = "F3_in_context", "darwinian"
        elif condition == "evolved_arm_s":
            mode, inh = "F1_grad", "hybrid"
        else:
            raise ValueError(condition)

        best_w = w_init.copy()
        best_s = -1e9
        parent_g = base
        parent_w = w_init.copy()
        archive.insert(base, -1.0, 0.2, 0.2)

        for i in range(total_eval_budget):
            g = mutate_genome(archive.sample_parent(rng), rng)
            core = [n for n in g.nodes if n.block_type == "Memory/Core"][0]
            lr = float(np.clip(0.22 + core.lr * 3.0, 0.05, 0.45))
            pc = float(np.clip(0.18 + core.plasticity_coef, 0.05, 0.45))
            impl = "cfc" if condition == "evolved_F3_arm_m" else core.impl

            if inh == "darwinian":
                w_cand = rng.normal(0.0, 0.2, size=(3, 4)).astype(np.float32)
            elif inh == "lamarckian":
                w_cand = parent_w + rng.normal(0.0, 0.05, size=(3, 4)).astype(np.float32)
            else:  # hybrid distillation toward parent
                w_cand = 0.7 * parent_w + 0.3 * rng.normal(0.0, 0.2, size=(3, 4)).astype(np.float32)

            s_late, s_early = _eval_agent_on_physics(
                w_cand, mode, lr, pc, core.time_constant, impl, seed * 100 + i, physics_shift=0.5, use_scaffolds=use_scaffolds
            )
            archive.insert(g, s_late, len(g.nodes) / 8.0, np.clip((s_early + 2.0) / 2.0, 0.0, 1.0))
            if s_late > best_s:
                best_s = s_late
                best_w = w_cand.copy()
                parent_g = g
                parent_w = w_cand.copy()
                genome_info = (mode, lr, pc, core.time_constant, impl, use_scaffolds)

    # Evaluate on held-out seeds, shifted physics ranges (1.5x), and novel niche (2.5x)
    mode, lr, pc, tc, impl, use_scaf = genome_info
    transfer_scores = []
    retention_scores = []
    for eval_i in range(12):
        shift = 1.5 if eval_i < 6 else 2.5
        sl, se = _eval_agent_on_physics(
            best_w, mode, lr, pc, tc, impl, 90000 + seed * 100 + eval_i, physics_shift=shift, use_scaffolds=use_scaf
        )
        transfer_scores.append(sl)
        retention_scores.append(se)

    return {
        "heldout_transfer": float(np.mean(transfer_scores)),
        "retention": float(np.mean(retention_scores)),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2 Two Timescales & Arm M vs Arm S")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("results/phase2_results.json"))
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    prereg_path = root / "homeo" / "prereg" / "phase2_prereg.json"
    lock_path = root / "homeo" / "prereg" / "phase2_prereg.lock.json"
    if not lock_path.exists() or not verify_lock_record(prereg_path, lock_path):
        raise SystemExit("phase2_prereg.json must be locked before running.")
    _, prereg_hash = load_json_with_hash(prereg_path)

    conditions = [
        "fixed_hand_F1",
        "evolved_F1_darwinian",
        "evolved_F2_hebbian_darwinian",
        "evolved_F2_hebbian_lamarckian",
        "evolved_F2_hebbian_hybrid",
        "evolved_F3_arm_m",
        "evolved_arm_s",
    ]
    raw: Dict[str, List[Dict[str, float]]] = {}
    summary: Dict[str, dict] = {}
    t0 = time.perf_counter()

    for cond in conditions:
        rows = [_run_condition_seed(cond, s) for s in range(args.seeds)]
        raw[cond] = rows
        t_ci = bootstrap_mean_ci(np.array([r["heldout_transfer"] for r in rows]), n_resamples=4000, seed=0)
        r_ci = bootstrap_mean_ci(np.array([r["retention"] for r in rows]), n_resamples=4000, seed=1)
        summary[cond] = {"heldout_transfer_ci": t_ci.to_dict(), "retention_ci": r_ci.to_dict()}
        print(
            f"[{cond:30s}] transfer={t_ci.estimate:+.3f} [{t_ci.low:+.3f}, {t_ci.high:+.3f}] "
            f"ret={r_ci.estimate:+.3f}",
            flush=True,
        )

    # H4: Best evolved vs fixed_hand_F1
    evolved_names = [c for c in conditions if c != "fixed_hand_F1"]
    best_evo = max(evolved_names, key=lambda c: summary[c]["heldout_transfer_ci"]["estimate"])
    h4_ci, h4_g = summarize_paired_comparison(
        np.array([r["heldout_transfer"] for r in raw[best_evo]]),
        np.array([r["heldout_transfer"] for r in raw["fixed_hand_F1"]]),
        n_resamples=4000,
    )

    # H8: Arm M vs Arm S
    arm_m_vs_s_ci, arm_m_vs_s_g = summarize_paired_comparison(
        np.array([r["heldout_transfer"] for r in raw["evolved_F3_arm_m"]]),
        np.array([r["heldout_transfer"] for r in raw["evolved_arm_s"]]),
        n_resamples=4000,
    )
    margin = 0.05
    arm_m_keeps_up = arm_m_vs_s_ci.estimate >= -margin

    report = {
        "phase": "phase2",
        "seeds": args.seeds,
        "wall_clock_sec": round(time.perf_counter() - t0, 2),
        "conditions": summary,
        "h4_best_evolved_vs_fixed": {
            "best_evolved": best_evo,
            "diff_ci": h4_ci.to_dict(),
            "hedges_g": h4_g,
            "h4_supported": bool(h4_ci.low > 0.0),
        },
        "h8_arm_m_vs_arm_s": {
            "diff_ci_m_minus_s": arm_m_vs_s_ci.to_dict(),
            "hedges_g": arm_m_vs_s_g,
            "arm_m_keeps_up_within_margin": bool(arm_m_keeps_up),
            "winner": "Arm M" if arm_m_keeps_up else "Arm S (run component ablation)",
        },
        "run_record": build_run_record(
            canonical_sha256({"conditions": conditions, "seeds": args.seeds}),
            prereg_hash,
            list(range(args.seeds)),
        ).to_dict(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
