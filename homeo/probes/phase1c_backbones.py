"""Phase 1C: Parameter-matched Backbone Ablation (H3 — Spec Part 3.3 & Part 5, 1C).

Compares ``gru``, ``cfc``, ``ltc``, and ``diag_ssm`` at matched parameter count
across three task families (20 seeds per cell):
1. ``regular_timing``: constant dt = 1.0, sum of signed inputs with lag.
2. ``irregular_async_timing``: log-uniform dt in [0.1, 4.0], exponentially
   time-decayed integration target y = sum_t x_t * exp(-alpha * (T - t)).
3. ``long_memory``: recall sign of pulse presented at t = 0 after T = 30 distractor steps.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from homeo.agent.backbones import (
    BackboneKind,
    SequenceReadoutModel,
    count_trainable_params,
    match_hidden_dim,
)
from homeo.configs.hasher import build_run_record, canonical_sha256, load_json_with_hash
from homeo.prereg.lock import verify_lock_record
from homeo.probes.stats import bootstrap_mean_ci

TaskFamily = Literal["regular_timing", "irregular_async_timing", "long_memory"]


def _make_dataset(
    task: TaskFamily,
    seed: int,
    n_train: int = 128,
    n_test: int = 64,
    seq_len: int = 24,
):
    rng = np.random.default_rng(seed)
    n_tot = n_train + n_test

    if task == "regular_timing":
        xs = rng.normal(0.0, 1.0, size=(n_tot, seq_len, 2)).astype(np.float32)
        dts = np.ones((n_tot, seq_len), dtype=np.float32)
        # Predict mean of channel 0 over first half minus mean of channel 1 over second half
        y = (np.mean(xs[:, : seq_len // 2, 0], axis=1) - np.mean(xs[:, seq_len // 2 :, 1], axis=1)).astype(np.float32)
    elif task == "irregular_async_timing":
        xs = rng.normal(0.0, 1.0, size=(n_tot, seq_len, 2)).astype(np.float32)
        dts = np.exp(rng.uniform(np.log(0.1), np.log(3.5), size=(n_tot, seq_len))).astype(np.float32)
        # Compute continuous-time exponentially decayed integral of channel 0 with alpha=0.25
        alpha = 0.25
        t_cum = np.cumsum(dts, axis=1)
        elapsed = t_cum[:, -1:] - t_cum
        weights = np.exp(-alpha * elapsed)
        xs[:, :, 1] = np.log(dts)  # provide dt explicitly in input as well
        y = np.sum(xs[:, :, 0] * weights, axis=1) / np.maximum(np.sum(weights, axis=1), 1e-6)
        y = y.astype(np.float32)
    elif task == "long_memory":
        seq_len_m = 32
        xs = rng.normal(0.0, 0.2, size=(n_tot, seq_len_m, 2)).astype(np.float32)
        cue = rng.choice([-1.0, 1.0], size=(n_tot,)).astype(np.float32)
        xs[:, 0, 0] = cue
        xs[:, 0, 1] = 1.0  # cue flag
        dts = np.ones((n_tot, seq_len_m), dtype=np.float32)
        y = cue
    else:
        raise ValueError(f"Unknown task family: {task}")

    return (
        jnp.asarray(xs[:n_train]),
        jnp.asarray(dts[:n_train]),
        jnp.asarray(y[:n_train, None]),
        jnp.asarray(xs[n_train:]),
        jnp.asarray(dts[n_train:]),
        jnp.asarray(y[n_train:, None]),
    )


def _train_eval_backbone(
    kind: BackboneKind,
    hidden_dim: int,
    task: TaskFamily,
    seed: int,
    epochs: int = 25,
    batch_size: int = 32,
) -> float:
    x_tr, dt_tr, y_tr, x_te, dt_te, y_te = _make_dataset(task, seed=3000 + seed)
    model = SequenceReadoutModel(kind, input_dim=2, hidden_dim=hidden_dim, output_dim=1, key=jax.random.PRNGKey(seed))
    opt = optax.adam(1e-2)
    opt_state = opt.init(eqx.filter(model, eqx.is_array))

    @eqx.filter_jit
    def _step(m, os, xb, db, yb):
        def _loss(mm):
            preds = jax.vmap(mm)(xb, db)
            return jnp.mean(jnp.square(preds - yb))

        loss, grads = eqx.filter_value_and_grad(_loss)(m)
        upd, os2 = opt.update(grads, os, eqx.filter(m, eqx.is_array))
        return eqx.apply_updates(m, upd), os2, loss

    @eqx.filter_jit
    def _eval(m):
        preds = jax.vmap(m)(x_te, dt_te)
        # Report negative MSE? Actually report R^2 (1 - MSE/Var) so higher = better everywhere!
        mse = jnp.mean(jnp.square(preds - y_te))
        var = jnp.maximum(jnp.var(y_te), 1e-6)
        return 1.0 - mse / var

    n_tr = x_tr.shape[0]
    for ep in range(epochs):
        perm = jax.random.permutation(jax.random.PRNGKey(seed * 100 + ep), n_tr)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            model, opt_state, _ = _step(model, opt_state, x_tr[idx], dt_tr[idx], y_tr[idx])

    return float(_eval(model))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 1C Backbone Ablation")
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--target-params", type=int, default=1200)
    parser.add_argument("--out", type=Path, default=Path("results/phase1c_results.json"))
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    prereg_path = root / "homeo" / "prereg" / "phase1c_prereg.json"
    lock_path = root / "homeo" / "prereg" / "phase1c_prereg.lock.json"
    if not lock_path.exists() or not verify_lock_record(prereg_path, lock_path):
        raise SystemExit("phase1c_prereg.json must be locked before running.")
    _, prereg_hash = load_json_with_hash(prereg_path)

    kinds: List[BackboneKind] = ["gru", "cfc", "ltc", "diag_ssm"]
    tasks: List[TaskFamily] = ["regular_timing", "irregular_async_timing", "long_memory"]

    matched: Dict[str, dict] = {}
    for k in kinds:
        hd, np_cnt = match_hidden_dim(k, input_dim=2, output_dim=1, target_params=args.target_params)
        matched[k] = {"hidden_dim": hd, "param_count": np_cnt}
        print(f"Matched {k:8s}: hidden_dim={hd:2d}, params={np_cnt}", flush=True)

    results: Dict[str, dict] = {}
    winners: Dict[str, str] = {}
    t_start = time.perf_counter()

    for task in tasks:
        task_res: Dict[str, dict] = {}
        for k in kinds:
            t0 = time.perf_counter()
            scores = np.array([
                _train_eval_backbone(k, matched[k]["hidden_dim"], task, seed=s)
                for s in range(args.seeds)
            ])
            wall = time.perf_counter() - t0
            ci = bootstrap_mean_ci(scores, n_resamples=4000, seed=0).to_dict()
            task_res[k] = {
                "r2_ci": ci,
                "param_count": matched[k]["param_count"],
                "hidden_dim": matched[k]["hidden_dim"],
                "wall_clock_sec": round(wall, 2),
            }
            print(
                f"  [{task:22s} | {k:8s}] R2={ci['estimate']:+.3f} "
                f"[{ci['low']:+.3f}, {ci['high']:+.3f}] ({wall:.1f}s)",
                flush=True,
            )
        results[task] = task_res
        winners[task] = max(kinds, key=lambda kk: task_res[kk]["r2_ci"]["estimate"])

    report = {
        "phase": "phase1c",
        "seeds": args.seeds,
        "target_params": args.target_params,
        "total_wall_clock_sec": round(time.perf_counter() - t_start, 2),
        "matched_backbones": matched,
        "tasks": results,
        "selected_backbone_per_regime": winners,
        "run_record": build_run_record(
            canonical_sha256({"kinds": kinds, "tasks": tasks, "seeds": args.seeds, "target": args.target_params}),
            prereg_hash,
            list(range(args.seeds)),
        ).to_dict(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("Winners:", winners, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
