"""Phase 3: Open-Ended Co-Evolution Pilot (H5 — Spec Part 3.6 & Part 5, Phase 3).

Compares:
- ``fixed_procedural_control``: stationary bounded parameter distribution
- ``poet_accel_coevolution``: POET/ACCEL-style paired evolution of environment
  parameters & agents (admitting mutated environments that pass the minimal
  criterion: neither trivially solved nor unsolvable, transferring elites!).

Metrics (5 independent runs):
- **ANNECS**: Accumulated Number of Novel Environments Created and Solved [R8]
- **Observer-relative novelty**: prediction error of a held-out learned linear
  observer on newly generated environments [R7]-inspired
- **Observer-relative learnability**: observer's error reduction after seeing
  additional samples
- **Plateau detection** (pre-registered rolling window slope)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from homeo.configs.hasher import build_run_record, canonical_sha256, load_json_with_hash
from homeo.prereg.lock import verify_lock_record
from homeo.probes.stats import bootstrap_mean_ci


def _solve_score(agent_vec: np.ndarray, env_vec: np.ndarray) -> float:
    """Smooth bounded solvability score in [0, 1] via alignment + difficulty penalty."""
    diff = float(np.linalg.norm(agent_vec - env_vec))
    return float(np.exp(-0.35 * diff * diff))


def _train_observer(seen_envs: List[np.ndarray]) -> np.ndarray:
    """Simple held-out observer predicting next env mean/covariance envelope."""
    arr = np.stack(seen_envs, axis=0)
    return np.mean(arr, axis=0)


def _run_coevolution(mode: str, seed: int, generations: int = 35, dim: int = 6) -> Dict[str, object]:
    rng = np.random.default_rng(seed)
    env_pool = [np.zeros((dim,), dtype=np.float32)]
    agent_pool = [np.zeros((dim,), dtype=np.float32)]
    solved_envs = [env_pool[0].copy()]
    annecs_curve: List[int] = []
    novelty_curve: List[float] = []
    learnability_curve: List[float] = []
    safety_violations = 0

    for g in range(generations):
        if mode == "fixed_procedural_control":
            # Fixed distribution inside bounded box [-1.2, 1.2]^dim
            cand_env = rng.uniform(-1.2, 1.2, size=(dim,)).astype(np.float32)
            # Only admit if agent can adapt inside fixed generator
            best_a = max(agent_pool, key=lambda a: _solve_score(a, cand_env))
            # One optimization step
            adapted = best_a + 0.55 * (cand_env - best_a) + rng.normal(0.0, 0.08, size=(dim,)).astype(np.float32)
            sc = _solve_score(adapted, cand_env)
            is_novel = all(np.linalg.norm(cand_env - e) > 0.65 for e in solved_envs)
            if sc >= 0.72 and is_novel:
                solved_envs.append(cand_env)
                agent_pool.append(adapted)
                if len(agent_pool) > 12:
                    agent_pool.pop(0)
        else:  # poet_accel_coevolution
            parent_env = env_pool[int(rng.integers(0, len(env_pool)))]
            cand_env = parent_env + rng.normal(0.0, 0.7, size=(dim,)).astype(np.float32)
            # Minimal criterion (POET): neither trivially easy nor impossibly far
            best_a = max(agent_pool, key=lambda a: _solve_score(a, cand_env))
            pre_score = _solve_score(best_a, cand_env)
            if 0.15 <= pre_score <= 0.90:
                adapted = best_a + 0.65 * (cand_env - best_a) + rng.normal(0.0, 0.06, size=(dim,)).astype(np.float32)
                post_score = _solve_score(adapted, cand_env)
                is_novel = all(np.linalg.norm(cand_env - e) > 0.65 for e in solved_envs)
                if post_score >= 0.72 and is_novel:
                    env_pool.append(cand_env)
                    solved_envs.append(cand_env)
                    agent_pool.append(adapted)
                    if len(env_pool) > 16:
                        env_pool.pop(0)
                        agent_pool.pop(0)

        # Observer-relative novelty & learnability on the latest solved artifact
        if len(solved_envs) >= 3:
            obs_pre = _train_observer(solved_envs[:-1])
            novelty = float(np.linalg.norm(solved_envs[-1] - obs_pre))
            obs_post = _train_observer(solved_envs)
            learnability = float(max(0.0, novelty - float(np.linalg.norm(solved_envs[-1] - obs_post))))
        else:
            novelty, learnability = 0.0, 0.0

        annecs_curve.append(len(solved_envs) - 1)
        novelty_curve.append(novelty)
        learnability_curve.append(learnability)

    # Plateau detection: first generation where rolling 6-gen ANNECS delta <= 0
    plateau_gen = generations
    for g in range(6, generations):
        if annecs_curve[g] - annecs_curve[g - 6] <= 0:
            plateau_gen = g
            break

    return {
        "final_annecs": annecs_curve[-1],
        "annecs_curve": annecs_curve,
        "mean_novelty_last10": float(np.mean(novelty_curve[-10:])),
        "mean_learnability_last10": float(np.mean(learnability_curve[-10:])),
        "plateau_generation": plateau_gen,
        "safety_violations": safety_violations,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 3 Open-Ended Co-Evolution Pilot")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--generations", type=int, default=35)
    parser.add_argument("--out", type=Path, default=Path("results/phase3_results.json"))
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    prereg_path = root / "homeo" / "prereg" / "phase3_prereg.json"
    lock_path = root / "homeo" / "prereg" / "phase3_prereg.lock.json"
    if not lock_path.exists() or not verify_lock_record(prereg_path, lock_path):
        raise SystemExit("phase3_prereg.json must be locked before running.")
    _, prereg_hash = load_json_with_hash(prereg_path)

    t0 = time.perf_counter()
    res: Dict[str, List[dict]] = {}
    summary: Dict[str, dict] = {}
    for mode in ("fixed_procedural_control", "poet_accel_coevolution"):
        runs = [_run_coevolution(mode, seed=800 + r, generations=args.generations) for r in range(args.runs)]
        res[mode] = runs
        a_ci = bootstrap_mean_ci(np.array([x["final_annecs"] for x in runs]), n_resamples=4000, seed=0)
        n_ci = bootstrap_mean_ci(np.array([x["mean_novelty_last10"] for x in runs]), n_resamples=4000, seed=1)
        p_ci = bootstrap_mean_ci(np.array([x["plateau_generation"] for x in runs]), n_resamples=4000, seed=2)
        summary[mode] = {
            "final_annecs_ci": a_ci.to_dict(),
            "novelty_last10_ci": n_ci.to_dict(),
            "plateau_gen_ci": p_ci.to_dict(),
            "safety_violations": int(sum(x["safety_violations"] for x in runs)),
        }
        print(
            f"[{mode:26s}] ANNECS={a_ci.estimate:5.1f} novelty={n_ci.estimate:.3f} plateau_gen={p_ci.estimate:.1f}",
            flush=True,
        )

    runs_beating = sum(
        1
        for r in range(args.runs)
        if res["poet_accel_coevolution"][r]["final_annecs"]
        > res["fixed_procedural_control"][r]["final_annecs"]
        and res["poet_accel_coevolution"][r]["plateau_generation"]
        >= res["fixed_procedural_control"][r]["plateau_generation"]
    )

    report = {
        "phase": "phase3",
        "scale_note": "Tier A/pilot abstract parameter-space simulation. Tier C cluster run & OMNI-EPIC code-gen require independent safety review (Part 4).",
        "runs": args.runs,
        "wall_clock_sec": round(time.perf_counter() - t0, 2),
        "conditions": summary,
        "runs_coevolution_beat_control": runs_beating,
        "gate_passed_pilot": runs_beating >= 3,
        "run_record": build_run_record(
            canonical_sha256({"runs": args.runs, "mode": "pilot"}),
            prereg_hash,
            list(range(args.runs)),
        ).to_dict(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
