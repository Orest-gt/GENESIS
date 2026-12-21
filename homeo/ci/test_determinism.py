"""CI test: Determinism for fixed seeds on the same hardware (Spec Part 7)."""

import jax
import jax.numpy as jnp

from homeo.world.config import WorldConfig
from homeo.world.homeolife import NUM_ACTIONS, reset, step


def _run_rollout(seed: int, steps: int = 80, jit: bool = False):
    cfg = WorldConfig(max_steps=steps, partner_enabled=True, exogenous_interrupt_prob=0.05)
    k_reset, k_rollout = jax.random.split(jax.random.PRNGKey(seed))
    state, obs0 = reset(k_reset, cfg)
    keys = jax.random.split(k_rollout, steps)

    def _step_fn(s, k):
        ka, ks = jax.random.split(k)
        act = jax.random.randint(ka, (), 0, NUM_ACTIONS, dtype=jnp.int32)
        s_next, out = step(ks, s, act, cfg)
        return s_next, (out.obs, out.reward, out.done, out.info.needs_true)

    if jit:
        _step_fn = jax.jit(_step_fn)

    final_state, traj = jax.lax.scan(_step_fn, state, keys)
    return obs0, final_state, traj


def test_fixed_seed_rollout_is_deterministic() -> None:
    obs0_a, state_a, (obs_a, rew_a, done_a, needs_a) = _run_rollout(seed=1234, jit=True)
    obs0_b, state_b, (obs_b, rew_b, done_b, needs_b) = _run_rollout(seed=1234, jit=True)

    assert jnp.array_equal(obs0_a, obs0_b)
    assert jnp.array_equal(obs_a, obs_b)
    assert jnp.array_equal(rew_a, rew_b)
    assert jnp.array_equal(done_a, done_b)
    assert jnp.array_equal(needs_a, needs_b)
    assert jnp.array_equal(state_a.energy_grid, state_b.energy_grid)
    assert jnp.array_equal(state_a.hydration_grid, state_b.hydration_grid)
    assert jnp.array_equal(state_a.pos, state_b.pos)


def test_different_seeds_diverge() -> None:
    obs0_a, _, (obs_a, rew_a, _, _) = _run_rollout(seed=1, jit=True)
    obs0_b, _, (obs_b, rew_b, _, _) = _run_rollout(seed=2, jit=True)
    assert not jnp.array_equal(obs0_a, obs0_b) or not jnp.array_equal(rew_a, rew_b)
