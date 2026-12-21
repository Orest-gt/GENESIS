"""Canonical JSON hashing and immutable run record helper (Spec Part 4 & 7)."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple


def canonical_sha256(obj: Any) -> str:
    """Compute a deterministic SHA-256 hex digest of a JSON-serialisable object."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    """Compute SHA-256 digest of raw file bytes."""
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_json_with_hash(path: str | Path) -> Tuple[Dict[str, Any], str]:
    """Load a JSON config file and return (data, canonical_sha256)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data, canonical_sha256(data)


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "uncommitted"


def _package_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in ("jax", "jaxlib", "optax", "equinox", "numpy"):
        try:
            mod = __import__(pkg)
            versions[pkg] = str(getattr(mod, "__version__", "unknown"))
        except Exception:
            versions[pkg] = "not-installed"
    return versions


@dataclass(frozen=True)
class RunRecord:
    """Immutable provenance record stored with every experimental run."""

    timestamp_utc: str
    config_hash: str
    prereg_hash: str
    git_commit: str
    seeds: List[int]
    hardware: Dict[str, str]
    library_versions: Dict[str, str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_run_record(
    config_hash: str,
    prereg_hash: str,
    seeds: List[int],
) -> RunRecord:
    """Capture hardware, git commit, library versions, and hash anchors."""
    import jax

    devices = [f"{d.platform}:{d.device_kind}" for d in jax.devices()]
    hardware = {
        "os": platform.platform(),
        "processor": platform.processor() or "unknown",
        "jax_devices": ",".join(devices),
    }
    return RunRecord(
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        config_hash=config_hash,
        prereg_hash=prereg_hash,
        git_commit=_git_commit(),
        seeds=list(seeds),
        hardware=hardware,
        library_versions=_package_versions(),
    )
