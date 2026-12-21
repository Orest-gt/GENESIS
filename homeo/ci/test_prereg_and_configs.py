"""CI test: Pre-registration SHA-256 locks, config hashing, and plasticity probes."""

from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from homeo.configs.hasher import build_run_record, load_json_with_hash
from homeo.drive.module import DriveConfig
from homeo.prereg.lock import create_lock_record, save_lock_record, verify_lock_record
from homeo.probes.plasticity import dead_unit_fraction, effective_feature_rank


def test_drive_config_validation_and_hash() -> None:
    cfg = DriveConfig()
    h1 = cfg.config_hash()
    h2 = DriveConfig(need_names=cfg.need_names, weights=cfg.weights).config_hash()
    assert h1 == h2 and len(h1) == 64

    with pytest.raises(ValueError):
        DriveConfig(weights=(1.0, 0.0, 0.5))  # non-positive weight rejected
    with pytest.raises(ValueError):
        DriveConfig(weights=(1.0, 1.0))       # length mismatch rejected


def test_prereg_lock_detects_tampering(tmp_path: Path) -> None:
    prereg_file = tmp_path / "phase0_test.json"
    lock_file = tmp_path / "phase0_test.lock.json"
    prereg_file.write_text('{"threshold": 0.8}\n', encoding="utf-8")

    rec = create_lock_record(prereg_file)
    save_lock_record(rec, lock_file)
    assert verify_lock_record(prereg_file, lock_file)

    # Cannot silently overwrite existing lock
    with pytest.raises(FileExistsError):
        save_lock_record(rec, lock_file)

    # Editing pre-registration breaks the SHA-256 check
    prereg_file.write_text('{"threshold": 0.5}\n', encoding="utf-8")
    assert not verify_lock_record(prereg_file, lock_file)


def test_phase0_config_and_run_record() -> None:
    root = Path(__file__).resolve().parents[2]
    cfg_data, cfg_hash = load_json_with_hash(root / "homeo" / "configs" / "phase0_default.json")
    _, prereg_hash = load_json_with_hash(root / "homeo" / "prereg" / "phase0_prereg.json")
    assert "reset_price_sweep" in cfg_data
    rec = build_run_record(cfg_hash, prereg_hash, seeds=[0, 1, 2])
    assert rec.config_hash == cfg_hash
    assert rec.prereg_hash == prereg_hash
    assert "jax" in rec.library_versions


def test_plasticity_metrics() -> None:
    # Half dead units (2 of 4 columns are zero)
    acts = jnp.array([[1.0, 0.0, -2.0, 0.0], [0.5, 0.0, 1.5, 0.0]])
    assert float(dead_unit_fraction(acts, tol=1e-3)) == pytest.approx(0.5)

    # Rank-1 matrix has effective rank ~ 1
    v = jnp.arange(1, 9, dtype=jnp.float32)[:, None]
    rank1 = v @ jnp.ones((1, 5))
    assert float(effective_feature_rank(rank1)) == pytest.approx(1.0, abs=1e-4)

    # Random full-rank matrix has effective rank noticeably > 1
    rand_mat = jax.random.normal(jax.random.PRNGKey(0), (32, 6))
    assert float(effective_feature_rank(rand_mat)) > 4.0
