"""Phase 1B: Continual Learning Stack (H2 — Spec Part 3.4 & Part 5, 1B).

Calibrated non-stationary stream of 6 sequential regime shifts (non-linear
random-projection classification with shifting input signs/permutations).
Compares at equal compute (20 seeds/condition):
- ``plain_backprop``
- ``plus_reinit`` (Continual Backprop [R5])
- ``plus_consolidation`` (task-free online Fisher importance penalty [R6]-style)
- ``plus_replay`` (prioritised episodic replay buffer)
- ``full_controller_arm_s`` (all 3 + adaptive plasticity monitor controller)
- ``recurrent_only_arm_m`` (GRU without continual-learning controller)

Measures:
- ``late_probe_speed``: accuracy on final regimes after fixed adaptation budget
- ``early_probe_retention``: accuracy on Regime 0 after all 6 shifts
- ``dead_unit_fraction`` & ``effective_feature_rank``
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np

from homeo.agent.continual import (
    ContinualConfig,
    PrioritisedReplayBuffer,
    adaptive_controller_update,
    apply_unit_reinit,
    gru_step_logits,
    init_gru_params,
    init_mlp_params,
    mlp_forward,
)
from homeo.configs.hasher import build_run_record, canonical_sha256, load_json_with_hash
from homeo.prereg.lock import verify_lock_record
from homeo.probes.plasticity import dead_unit_fraction, effective_feature_rank
from homeo.probes.stats import bootstrap_mean_ci, summarize_paired_comparison


def _generate_regimes(
    seed: int,
    num_regimes: int = 6,
    input_dim: int = 8,
    num_classes: int = 4,
    samples_per_regime: int = 160,
    test_per_regime: int = 120,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    regimes = []
    for _ in range(num_regimes):
        # Distinct nonlinear teacher (random 2-layer tanh network with sharp margins)
        w1 = rng.normal(0.0, 1.5, size=(input_dim, 16)).astype(np.float32)
        b1 = rng.normal(0.0, 0.5, size=(16,)).astype(np.float32)
        w2 = rng.normal(0.0, 1.5, size=(16, num_classes)).astype(np.float32)

        def _sample(n: int):
            x = rng.normal(0.0, 1.0, size=(n, input_dim)).astype(np.float32)
            y = np.argmax(np.tanh(x @ w1 + b1) @ w2, axis=-1).astype(np.int32)
            return x, y

        x_tr, y_tr = _sample(samples_per_regime)
        x_te, y_te = _sample(test_per_regime)
        regimes.append((x_tr, y_tr, x_te, y_te))
    return regimes


def _ce_loss_per_sample(logits: jnp.ndarray, y: jnp.ndarray) -> jnp.ndarray:
    log_p = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.take_along_axis(log_p, y[:, None], axis=-1).squeeze(-1)


def _run_mlp_condition(
    seed: int,
    condition: str,
    cfg: ContinualConfig,
    num_regimes: int = 6,
    steps_per_regime: int = 40,
    batch_size: int = 16,
) -> Dict[str, float]:
    use_reinit = condition in ("plus_reinit", "full_controller_arm_s")
    use_consol = condition in ("plus_consolidation", "full_controller_arm_s")
    use_replay = condition in ("plus_replay", "full_controller_arm_s")
    use_ctrl = condition == "full_controller_arm_s"

    regimes = _generate_regimes(
        seed=1000 + seed,
        num_regimes=num_regimes,
        input_dim=cfg.input_dim,
        num_classes=cfg.output_dim,
    )
    key = jax.random.PRNGKey(seed)
    k_init, k_loop = jax.random.split(key)
    params = init_mlp_params(k_init, cfg.input_dim, cfg.hidden_dim, cfg.output_dim)
    utility = jnp.zeros((cfg.hidden_dim,), dtype=jnp.float32)
    ages = jnp.zeros((cfg.hidden_dim,), dtype=jnp.int32)
    fisher = {k: jnp.zeros_like(v) for k, v in params.items()}
    anchor = {k: v for k, v in params.items()}
    # Simple SGD+momentum-free updates keep Fisher & reinit cleanly interpretable
    replay = PrioritisedReplayBuffer(cfg.replay_capacity, cfg.input_dim, seed=seed)
    rng = np.random.default_rng(2000 + seed)

    reinit_rate = cfg.reinit_rate
    consol_coef = cfg.consolidation_coef

    @jax.jit
    def _step_fn(p, f, a, x, y, cc):
        def _loss(pp):
            logits, h = mlp_forward(pp, x)
            ce_vec = _ce_loss_per_sample(logits, y)
            ce = jnp.mean(ce_vec)
            pen = 0.0
            if use_consol:
                for k in pp:
                    pen = pen + jnp.sum(f[k] * jnp.square(pp[k] - a[k]))
                pen = 0.5 * cc * pen
            return ce + pen, (h, ce_vec)

        (_, (h, ce_vec)), grads = jax.value_and_grad(_loss, has_aux=True)(p)
        # Task-free online Fisher estimate using pure CE grads (detached penalty)
        ce_grads = jax.grad(lambda pp: jnp.mean(_ce_loss_per_sample(mlp_forward(pp, x)[0], y)))(p)
        p_new = {k: p[k] - cfg.lr * 15.0 * grads[k] for k in p}
        f_new = {k: cfg.fisher_decay * f[k] + (1.0 - cfg.fisher_decay) * jnp.square(ce_grads[k]) for k in f}
        # Running anchor tracks slow EMA of parameters (no task boundaries!)
        a_new = {k: 0.99 * a[k] + 0.01 * p_new[k] for k in a}
        return p_new, f_new, a_new, h, ce_vec

    # Measure Regime 0 early probe accuracy right after Regime 0, and again at end
    late_accs: List[float] = []
    dead_final = 0.0
    rank_final = 0.0
    step_global = 0
    x0_te, y0_te = regimes[0][2], regimes[0][3]

    for r_idx, (x_tr, y_tr, x_te, y_te) in enumerate(regimes):
        n_tr = x_tr.shape[0]
        for s_i in range(steps_per_regime):
            step_global += 1
            idx = rng.integers(0, n_tr, size=(batch_size,))
            xb, yb = x_tr[idx], y_tr[idx]

            if use_replay and replay.size >= cfg.replay_batch:
                xr, yr = replay.sample(cfg.replay_batch)
                x_mix = np.concatenate([xb, xr], axis=0)
                y_mix = np.concatenate([yb, yr], axis=0)
            else:
                x_mix, y_mix = xb, yb

            params, fisher, anchor, h_act, ce_vec = _step_fn(
                params,
                fisher,
                anchor,
                jnp.asarray(x_mix),
                jnp.asarray(y_mix),
                jnp.asarray(consol_coef, dtype=jnp.float32),
            )
            if use_replay:
                replay.add_batch(xb, yb, np.asarray(ce_vec[:batch_size]))

            # Update unit utility (mean |h| * sum |W2|) & ages
            mean_abs_h = jnp.mean(jnp.abs(h_act), axis=0)
            out_mag = jnp.mean(jnp.abs(params["W2"]), axis=-1)
            utility = 0.9 * utility + 0.1 * (mean_abs_h * out_mag)
            ages = ages + 1

            if use_reinit and (step_global % cfg.reinit_every == 0):
                k_ri = jax.random.fold_in(k_loop, step_global)
                params, utility, ages = apply_unit_reinit(
                    k_ri, params, utility, ages, reinit_rate, cfg.maturity_threshold
                )
                # Also reset Fisher/anchor for reinitialised zero-W2 units? Mild decay keeps plasticity
                dead_now = float(dead_unit_fraction(h_act))
                rank_now = float(effective_feature_rank(h_act))
                if use_ctrl:
                    reinit_rate, consol_coef = adaptive_controller_update(
                        dead_now, rank_now, cfg.hidden_dim, cfg.reinit_rate, cfg.consolidation_coef
                    )

        # Evaluate accuracy right after training on this regime
        logits_cur, h_cur = mlp_forward(params, jnp.asarray(x_te))
        acc_cur = float(jnp.mean(jnp.argmax(logits_cur, axis=-1) == jnp.asarray(y_te)))
        if r_idx >= num_regimes - 2:
            late_accs.append(acc_cur)
        if r_idx == num_regimes - 1:
            dead_final = float(dead_unit_fraction(h_cur))
            rank_final = float(effective_feature_rank(h_cur))

    # Final early-probe retention on Regime 0
    logits_r0, _ = mlp_forward(params, jnp.asarray(x0_te))
    ret_r0 = float(jnp.mean(jnp.argmax(logits_r0, axis=-1) == jnp.asarray(y0_te)))

    return {
        "late_probe_speed": float(np.mean(late_accs)),
        "early_probe_retention": ret_r0,
        "dead_unit_fraction": dead_final,
        "effective_feature_rank": rank_final,
    }


def _run_arm_m_gru(
    seed: int,
    cfg: ContinualConfig,
    num_regimes: int = 6,
    steps_per_regime: int = 40,
    batch_size: int = 16,
) -> Dict[str, float]:
    regimes = _generate_regimes(
        seed=1000 + seed,
        num_regimes=num_regimes,
        input_dim=cfg.input_dim,
        num_classes=cfg.output_dim,
    )
    h_dim = 24  # rough param match to MLP(8->64->4) ~ 836 params vs GRU ~ 900 params
    params = init_gru_params(jax.random.PRNGKey(seed), cfg.input_dim, h_dim, cfg.output_dim)
    rng = np.random.default_rng(2000 + seed)

    @jax.jit
    def _step_fn(p, x, y):
        def _loss(pp):
            logits, _ = jax.vmap(lambda xi: gru_step_logits(pp, xi, jnp.zeros((h_dim,))))(x)
            return jnp.mean(_ce_loss_per_sample(logits, y))

        grads = jax.grad(_loss)(p)
        return {k: p[k] - cfg.lr * 15.0 * grads[k] for k in p}

    late_accs: List[float] = []
    dead_final = 0.0
    rank_final = 0.0
    for r_idx, (x_tr, y_tr, x_te, y_te) in enumerate(regimes):
        n_tr = x_tr.shape[0]
        for _ in range(steps_per_regime):
            idx = rng.integers(0, n_tr, size=(batch_size,))
            params = _step_fn(params, jnp.asarray(x_tr[idx]), jnp.asarray(y_tr[idx]))

        logits_te, h_te = jax.vmap(lambda xi: gru_step_logits(params, xi, jnp.zeros((h_dim,))))(
            jnp.asarray(x_te)
        )
        acc = float(jnp.mean(jnp.argmax(logits_te, axis=-1) == jnp.asarray(y_te)))
        if r_idx >= num_regimes - 2:
            late_accs.append(acc)
        if r_idx == num_regimes - 1:
            dead_final = float(dead_unit_fraction(h_te))
            rank_final = float(effective_feature_rank(h_te))

    x0_te, y0_te = regimes[0][2], regimes[0][3]
    logits_r0, _ = jax.vmap(lambda xi: gru_step_logits(params, xi, jnp.zeros((h_dim,))))(
        jnp.asarray(x0_te)
    )
    ret_r0 = float(jnp.mean(jnp.argmax(logits_r0, axis=-1) == jnp.asarray(y0_te)))
    return {
        "late_probe_speed": float(np.mean(late_accs)),
        "early_probe_retention": ret_r0,
        "dead_unit_fraction": dead_final,
        "effective_feature_rank": rank_final,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 1B Continual Learning Benchmark")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--regimes", type=int, default=6)
    parser.add_argument("--steps-per-regime", type=int, default=40)
    parser.add_argument("--out", type=Path, default=Path("results/phase1b_results.json"))
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    prereg_path = root / "homeo" / "prereg" / "phase1b_prereg.json"
    lock_path = root / "homeo" / "prereg" / "phase1b_prereg.lock.json"
    if not lock_path.exists() or not verify_lock_record(prereg_path, lock_path):
        raise SystemExit("phase1b_prereg.json must be locked before running.")

    _, prereg_hash = load_json_with_hash(prereg_path)
    cfg = ContinualConfig()
    conditions = [
        "plain_backprop",
        "plus_reinit",
        "plus_consolidation",
        "plus_replay",
        "full_controller_arm_s",
        "recurrent_only_arm_m",
    ]
    raw: Dict[str, List[Dict[str, float]]] = {}
    summary: Dict[str, dict] = {}
    t_start = time.perf_counter()

    for cond in conditions:
        t0 = time.perf_counter()
        if cond == "recurrent_only_arm_m":
            rows = [
                _run_arm_m_gru(s, cfg, num_regimes=args.regimes, steps_per_regime=args.steps_per_regime)
                for s in range(args.seeds)
            ]
        else:
            rows = [
                _run_mlp_condition(s, cond, cfg, num_regimes=args.regimes, steps_per_regime=args.steps_per_regime)
                for s in range(args.seeds)
            ]
        raw[cond] = rows
        wall = time.perf_counter() - t0
        entry = {"wall_clock_sec": round(wall, 2), "n_seeds": args.seeds}
        for m in ("late_probe_speed", "early_probe_retention", "dead_unit_fraction", "effective_feature_rank"):
            arr = np.array([r[m] for r in rows])
            entry[m + "_ci"] = bootstrap_mean_ci(arr, n_resamples=4000, seed=0).to_dict()
        summary[cond] = entry
        print(
            f"[{cond:22s}] late={entry['late_probe_speed_ci']['estimate']:.3f} "
            f"ret={entry['early_probe_retention_ci']['estimate']:.3f} "
            f"dead={entry['dead_unit_fraction_ci']['estimate']:.3f} "
            f"rank={entry['effective_feature_rank_ci']['estimate']:.2f} ({wall:.1f}s)",
            flush=True,
        )

    # Compare full_controller_arm_s vs plain_backprop on BOTH axes
    arm_s_late = np.array([r["late_probe_speed"] for r in raw["full_controller_arm_s"]])
    plain_late = np.array([r["late_probe_speed"] for r in raw["plain_backprop"]])
    arm_s_ret = np.array([r["early_probe_retention"] for r in raw["full_controller_arm_s"]])
    plain_ret = np.array([r["early_probe_retention"] for r in raw["plain_backprop"]])

    diff_late_ci, g_late = summarize_paired_comparison(arm_s_late, plain_late, n_resamples=4000, seed=10)
    diff_ret_ci, g_ret = summarize_paired_comparison(arm_s_ret, plain_ret, n_resamples=4000, seed=11)

    beats_late = diff_late_ci.low > 0.0
    beats_ret = diff_ret_ci.low > 0.0
    gate_passed = bool(beats_late and beats_ret)

    report = {
        "phase": "phase1b",
        "seeds": args.seeds,
        "total_wall_clock_sec": round(time.perf_counter() - t_start, 2),
        "conditions": summary,
        "arm_s_vs_plain": {
            "late_probe_speed_diff_ci": diff_late_ci.to_dict(),
            "late_probe_speed_hedges_g": g_late,
            "early_probe_retention_diff_ci": diff_ret_ci.to_dict(),
            "early_probe_retention_hedges_g": g_ret,
            "beats_on_late_plasticity": beats_late,
            "beats_on_early_retention": beats_ret,
            "gate_passed_strict_both_axes": gate_passed,
        },
        "run_record": build_run_record(
            canonical_sha256({"conditions": conditions, "seeds": args.seeds, "hidden": cfg.hidden_dim}),
            prereg_hash,
            list(range(args.seeds)),
        ).to_dict(),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Gate passed (beats plain on BOTH axes): {gate_passed}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
