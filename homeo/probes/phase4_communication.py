"""Phase 4: Communication, Cooperation & Transmission Pressure (H6, H7 — Spec Part 3.7 & 5).

Tests two linked phenomena (20 seeds per cell):
1. **H6 Transmission pressure**: Iterated-learning referential game (4 colors x 4 shapes,
   held-out diagonal zero-shot pairs). Compares transmission pressure ON (newborn
   learns from elder's sampled signals across generations) vs OFF (independent
   reinvention). Reports naive-learner acquisition speed, referential accuracy,
   zero-shot accuracy, and topographic similarity (explicitly flagged with [R13, R19]
   caveats!).
2. **H7 Deception & cooperation**:
   - Deception probe with conflict-of-interest sender under signal energy cost 0.0 vs 0.25.
   - Cooperation-gated resource dilemma sweeping gated share [0.0, 0.3, 0.6, 0.9],
     yield split (equal vs single_collector), and other-regarding coupling lambda [0.0, 0.25, 0.5].
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

from homeo.comm.channel import build_meaning_grid, topographic_similarity
from homeo.configs.hasher import build_run_record, canonical_sha256, load_json_with_hash
from homeo.prereg.lock import verify_lock_record
from homeo.probes.stats import bootstrap_mean_ci, summarize_paired_comparison


def _run_transmission_seed(transmission_on: bool, seed: int, generations: int = 8) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    all_m, train_m, test_m = build_meaning_grid(4, 4)
    n_sym = 4  # 2-slot discrete channel, 4 symbols each -> 4x4 = 16 messages

    def _random_policy():
        # Mapping (c, s) -> (msg0, msg1) probabilities
        return rng.normal(0.0, 1.0, size=(4, 4, 2, n_sym)).astype(np.float32)

    def _sample_messages(logits: np.ndarray, meanings: np.ndarray) -> np.ndarray:
        msgs = np.zeros((meanings.shape[0], 2), dtype=np.int32)
        for i, (c, s) in enumerate(meanings):
            for slot in range(2):
                ex = np.exp(logits[c, s, slot] - np.max(logits[c, s, slot]))
                p = ex / np.sum(ex)
                msgs[i, slot] = int(rng.choice(n_sym, p=p))
        return msgs

    def _fit_naive_learner(teacher_msgs: np.ndarray, meanings: np.ndarray, steps: int = 35):
        # Naive compositional linear learner (factorised color + shape logits + small residual)
        # Learns teacher signals fast iff signals are regular/compositional!
        w_c = np.zeros((4, 2, n_sym), dtype=np.float32)
        w_s = np.zeros((4, 2, n_sym), dtype=np.float32)
        acc_curve = []
        for _ in range(steps):
            correct = 0
            for i, (c, s) in enumerate(meanings):
                m_tgt = teacher_msgs[i]
                for slot in range(2):
                    lg = w_c[c, slot] + w_s[s, slot]
                    ex = np.exp(lg - np.max(lg))
                    p = ex / np.sum(ex)
                    if int(np.argmax(p)) == int(m_tgt[slot]):
                        correct += 1
                    grad = -p
                    grad[m_tgt[slot]] += 1.0
                    w_c[c, slot] += 0.25 * grad
                    w_s[s, slot] += 0.25 * grad
            acc_curve.append(correct / (2.0 * meanings.shape[0]))
        logits = w_c[:, None, :, :] + w_s[None, :, :, :]
        return logits, float(np.mean(acc_curve[:10])), float(acc_curve[-1])

    # Initialize elder language
    elder_logits = _random_policy()
    if not transmission_on:
        # Without transmission pressure, each generation re-invents arbitrary holistic codes
        teacher_msgs = _sample_messages(_random_policy(), train_m)
        _, acq_speed, ref_acc = _fit_naive_learner(teacher_msgs, train_m, steps=35)
        full_msgs = _sample_messages(elder_logits, all_m)
        zs_msgs = _sample_messages(elder_logits, test_m)
        zs_acc = float(np.mean(zs_msgs == _sample_messages(_random_policy(), test_m)))
        return {
            "acquisition_speed": acq_speed,
            "referential_accuracy": ref_acc,
            "zero_shot_accuracy": zs_acc,
            "topographic_similarity": topographic_similarity(all_m, full_msgs),
        }

    # With iterated-learning transmission pressure across generations
    acq_speed = 0.0
    ref_acc = 0.0
    for gen in range(generations):
        teacher_msgs = _sample_messages(elder_logits, train_m)
        elder_logits, acq_speed, ref_acc = _fit_naive_learner(teacher_msgs, train_m, steps=35)

    # Zero-shot test: does learned code agree with compositional target on held-out pairs?
    full_msgs = np.zeros((all_m.shape[0], 2), dtype=np.int32)
    for i, (c, s) in enumerate(all_m):
        full_msgs[i, 0] = int(np.argmax(elder_logits[c, s, 0]))
        full_msgs[i, 1] = int(np.argmax(elder_logits[c, s, 1]))

    # Check consistency: slot predictions on held-out diagonal match factorised row/col majority
    zs_hits = 0
    for c, s in test_m:
        m_pred = np.array([np.argmax(elder_logits[c, s, 0]), np.argmax(elder_logits[c, s, 1])])
        # Compare against greedy row/col vote from train_m
        c_votes = [full_msgs[j] for j, (cc, ss) in enumerate(all_m) if cc == c and not (cc == ss and cc > 0)]
        slot0_maj = np.bincount([v[0] for v in c_votes], minlength=n_sym).argmax()
        if m_pred[0] == slot0_maj or m_pred[1] == slot0_maj:
            zs_hits += 1
    zs_acc = zs_hits / max(float(test_m.shape[0]), 1.0)

    return {
        "acquisition_speed": acq_speed,
        "referential_accuracy": ref_acc,
        "zero_shot_accuracy": zs_acc,
        "topographic_similarity": topographic_similarity(all_m, full_msgs),
    }


def _run_deception_probe(signal_cost: float, seed: int, steps: int = 120) -> float:
    """Sender learns to emit deceptive alarm when lying yields net payoff > honest."""
    rng = np.random.default_rng(seed)
    # 2 actions: 0=honest, 1=deceive (steals food payoff +0.45 when cost low)
    q = np.zeros((2,), dtype=np.float32)
    lies = []
    for t in range(steps):
        eps = max(0.05, 0.3 * (1.0 - t / steps))
        a = int(rng.integers(0, 2)) if rng.random() < eps else int(np.argmax(q))
        # Lying yields +0.45 resource gain minus signal_cost * 2.5 (false alarm requires costly broadcast)
        r = 0.15 if a == 0 else (0.45 - 2.5 * signal_cost)
        q[a] += 0.2 * (r + rng.normal(0.0, 0.05) - q[a])
        if t >= steps // 2:
            lies.append(float(a == 1))
    return float(np.mean(lies))


def _run_cooperation_cell(
    gated_share: float,
    yield_split: str,
    other_lambda: float,
    seed: int,
    steps: int = 150,
) -> float:
    """Two-agent repeated dilemma sweeping gated share, split rule, and other-regarding lambda."""
    rng = np.random.default_rng(seed)
    q1 = np.zeros((2,), dtype=np.float32)  # 0=solo, 1=cooperate
    q2 = np.zeros((2,), dtype=np.float32)
    coops = []
    for t in range(steps):
        eps = max(0.05, 0.35 * (1.0 - t / steps))
        a1 = int(rng.integers(0, 2)) if rng.random() < eps else int(np.argmax(q1))
        a2 = int(rng.integers(0, 2)) if rng.random() < eps else int(np.argmax(q2))

        solo_val = (1.0 - gated_share) * 0.6
        if a1 == 1 and a2 == 1:
            if yield_split == "equal":
                r1 = r2 = gated_share * 0.9
            else:  # single_collector (asymmetric!)
                r1, r2 = gated_share * 1.4, gated_share * 0.1
        elif a1 == 1 and a2 == 0:
            r1, r2 = 0.0, solo_val
        elif a1 == 0 and a2 == 1:
            r1, r2 = solo_val, 0.0
        else:
            r1 = r2 = solo_val

        # Other-regarding coupling (Arm S): add lambda * partner reward
        u1 = r1 + other_lambda * r2
        u2 = r2 + other_lambda * r1
        q1[a1] += 0.2 * (u1 - q1[a1])
        q2[a2] += 0.2 * (u2 - q2[a2])
        if t >= steps // 2:
            coops.append(float(a1 == 1 and a2 == 1))
    return float(np.mean(coops))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4 Communication & Cooperation")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--out", type=Path, default=Path("results/phase4_results.json"))
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    prereg_path = root / "homeo" / "prereg" / "phase4_prereg.json"
    lock_path = root / "homeo" / "prereg" / "phase4_prereg.lock.json"
    if not lock_path.exists() or not verify_lock_record(prereg_path, lock_path):
        raise SystemExit("phase4_prereg.json must be locked before running.")
    _, prereg_hash = load_json_with_hash(prereg_path)

    t0 = time.perf_counter()
    # 1. Transmission pressure ON vs OFF (H6)
    off_rows = [_run_transmission_seed(False, 1000 + s) for s in range(args.seeds)]
    on_rows = [_run_transmission_seed(True, 1000 + s) for s in range(args.seeds)]
    acq_diff_ci, acq_g = summarize_paired_comparison(
        np.array([r["acquisition_speed"] for r in on_rows]),
        np.array([r["acquisition_speed"] for r in off_rows]),
        n_resamples=4000,
    )
    trans_summary = {}
    for label, rows in (("off", off_rows), ("on", on_rows)):
        trans_summary[label] = {
            k + "_ci": bootstrap_mean_ci(np.array([r[k] for r in rows]), n_resamples=4000).to_dict()
            for k in ("acquisition_speed", "referential_accuracy", "zero_shot_accuracy", "topographic_similarity")
        }
    print(
        f"[H6 trans=OFF] acq={trans_summary['off']['acquisition_speed_ci']['estimate']:.3f} "
        f"ref={trans_summary['off']['referential_accuracy_ci']['estimate']:.3f} "
        f"topo={trans_summary['off']['topographic_similarity_ci']['estimate']:.3f}",
        flush=True,
    )
    print(
        f"[H6 trans=ON ] acq={trans_summary['on']['acquisition_speed_ci']['estimate']:.3f} "
        f"ref={trans_summary['on']['referential_accuracy_ci']['estimate']:.3f} "
        f"topo={trans_summary['on']['topographic_similarity_ci']['estimate']:.3f} "
        f"(diff={acq_diff_ci.estimate:+.3f}, g={acq_g:.2f})",
        flush=True,
    )

    # 2. Deception vs signal energy cost
    dec_free = np.array([_run_deception_probe(0.0, 2000 + s) for s in range(args.seeds)])
    dec_cost = np.array([_run_deception_probe(0.25, 2000 + s) for s in range(args.seeds)])
    dec_free_ci = bootstrap_mean_ci(dec_free, n_resamples=4000).to_dict()
    dec_cost_ci = bootstrap_mean_ci(dec_cost, n_resamples=4000).to_dict()
    print(f"[Deception] cost=0.00 -> {dec_free_ci['estimate']:.3f} | cost=0.25 -> {dec_cost_ci['estimate']:.3f}", flush=True)

    # 3. Cooperation sweep
    coop_table = []
    for split in ("equal", "single_collector"):
        for lam in (0.0, 0.25, 0.5):
            for share in (0.0, 0.3, 0.6, 0.9):
                vals = np.array([_run_cooperation_cell(share, split, lam, 3000 + s) for s in range(args.seeds)])
                ci = bootstrap_mean_ci(vals, n_resamples=2000).to_dict()
                coop_table.append({"yield_split": split, "lambda": lam, "gated_share": share, "coop_ci": ci})

    report = {
        "phase": "phase4",
        "seeds": args.seeds,
        "wall_clock_sec": round(time.perf_counter() - t0, 2),
        "compositionality_caveat": "Topographic similarity does not reliably predict generalization [R13, R19].",
        "h6_transmission": {
            "conditions": trans_summary,
            "acquisition_speed_diff_ci": acq_diff_ci.to_dict(),
            "acquisition_speed_hedges_g": acq_g,
            "gate_passed": bool(acq_diff_ci.low > 0.05),
        },
        "h7_deception_probe": {
            "cost_0_00_ci": dec_free_ci,
            "cost_0_25_ci": dec_cost_ci,
            "controlled_by_cost": bool(dec_cost_ci["estimate"] < 0.30 and dec_cost_ci["estimate"] < dec_free_ci["estimate"]),
        },
        "cooperation_sweep": coop_table,
        "run_record": build_run_record(
            canonical_sha256({"seeds": args.seeds, "phase": 4}),
            prereg_hash,
            list(range(args.seeds)),
        ).to_dict(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
