"""SHA-256 pre-registration lock record tooling (following practice in [R2])."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

from homeo.configs.hasher import canonical_sha256, file_sha256


@dataclass(frozen=True)
class LockRecord:
    """Immutable SHA-256 lock record binding a pre-registration file before any run."""

    prereg_path: str
    file_sha256: str
    canonical_sha256: str
    locked_at_utc: str
    amendment_of: str | None = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def create_lock_record(
    prereg_path: str | Path,
    amendment_of: str | None = None,
) -> LockRecord:
    """Create a SHA-256 lock record for a JSON pre-registration file."""
    p = Path(prereg_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    return LockRecord(
        prereg_path=p.name,
        file_sha256=file_sha256(p),
        canonical_sha256=canonical_sha256(data),
        locked_at_utc=datetime.now(timezone.utc).isoformat(),
        amendment_of=amendment_of,
    )


def save_lock_record(record: LockRecord, lock_path: str | Path) -> Path:
    """Write a lock record JSON to disk (fails if overwriting an existing lock)."""
    lp = Path(lock_path)
    if lp.exists():
        raise FileExistsError(
            f"Lock record already exists at {lp}; create a dated amendment instead."
        )
    lp.write_text(json.dumps(record.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return lp


def verify_lock_record(prereg_path: str | Path, lock_path: str | Path) -> bool:
    """Verify that a pre-registration file still matches its recorded SHA-256 lock."""
    p = Path(prereg_path)
    lp = Path(lock_path)
    rec = json.loads(lp.read_text(encoding="utf-8"))
    data = json.loads(p.read_text(encoding="utf-8"))
    return (
        file_sha256(p) == rec["file_sha256"]
        and canonical_sha256(data) == rec["canonical_sha256"]
    )
