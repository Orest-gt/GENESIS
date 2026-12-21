"""Unit tests for Phase 1B-4 modules (continual, backbones, evo, comm)."""

import jax
import jax.numpy as jnp
import numpy as np

from homeo.agent.backbones import (
    SequenceReadoutModel,
    count_trainable_params,
    match_hidden_dim,
)
from homeo.agent.continual import (
    PrioritisedReplayBuffer,
    adaptive_controller_update,
    apply_unit_reinit,
    init_mlp_params,
    mlp_forward,
)
from homeo.comm.channel import build_meaning_grid, topographic_similarity
from homeo.evo.genome import (
    BlockNode,
    Edge,
    Genome,
    MAPElitesArchive,
    minimal_arm_m_genome,
    mutate_genome,
)


def test_continual_reinit_and_replay() -> None:
    params = init_mlp_params(jax.random.PRNGKey(0), 4, 8, 2)
    _, h = mlp_forward(params, jnp.ones((5, 4)))
    assert h.shape == (5, 8)
    util = jnp.arange(8, dtype=jnp.float32)
    ages = jnp.full((8,), 20, dtype=jnp.int32)
    new_p, new_u, new_a = apply_unit_reinit(jax.random.PRNGKey(1), params, util, ages, 0.25, 10)
    # Lowest-utility units (0 and 1) should be reset with zero outgoing weights
    assert bool(jnp.allclose(new_p["W2"][:2, :], 0.0))
    assert int(new_a[0]) == 0 and float(new_u[0]) == 0.0

    r_new, c_new = adaptive_controller_update(0.2, 1.0, 64, 0.02, 10.0)
    assert r_new > 0.02 and c_new < 10.0

    buf = PrioritisedReplayBuffer(10, 4, seed=0)
    buf.add_batch(np.ones((3, 4), dtype=np.float32), np.array([0, 1, 2], dtype=np.int32), np.array([1.0, 2.0, 3.0]))
    xs, ys = buf.sample(2)
    assert xs.shape == (2, 4) and ys.shape == (2,)


def test_backbones_forward_and_param_matching() -> None:
    xs = jnp.ones((6, 2))
    dts = jnp.array([0.2, 1.5, 0.5, 2.0, 0.1, 1.0], dtype=jnp.float32)
    for kind in ("gru", "cfc", "ltc", "diag_ssm"):
        hd, cnt = match_hidden_dim(kind, 2, 1, target_params=800)
        assert abs(cnt - 800) < 250
        m = SequenceReadoutModel(kind, 2, hd, 1, jax.random.PRNGKey(0))
        assert count_trainable_params(m) == cnt
        out = m(xs, dts)
        assert out.shape == (1,) and bool(jnp.all(jnp.isfinite(out)))


def test_genome_cycle_validator_and_archive() -> None:
    arm_m = minimal_arm_m_genome()
    assert arm_m.has_valid_cycles()

    # Pure synchronous cycle Sense -> Act -> Sense (no Memory/Core) must be rejected
    bad = Genome(
        nodes=(
            BlockNode(0, "Sense", "linear", 8, 1.0, 0.0, 0.0),
            BlockNode(1, "Act", "linear", 8, 1.0, 0.0, 0.0),
        ),
        edges=(Edge(0, 1), Edge(1, 0)),
    )
    assert not bad.has_valid_cycles()

    rng = np.random.default_rng(0)
    arch = MAPElitesArchive(4, 4)
    assert arch.insert(arm_m, 0.5, 0.2, 0.3)
    assert arch.coverage() > 0.0
    child = mutate_genome(arm_m, rng)
    assert child.has_valid_cycles()


def test_comm_helpers() -> None:
    all_m, tr_m, te_m = build_meaning_grid(4, 4)
    assert all_m.shape[0] == 16 and tr_m.shape[0] == 13 and te_m.shape[0] == 3
    # Perfectly compositional identity code has topographic similarity == 1.0
    assert topographic_similarity(all_m, all_m) > 0.99
