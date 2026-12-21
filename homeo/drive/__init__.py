"""Immutable Drive Module and Conservation Auditor.

Boundary rule (Spec Part 3.1 & Part 7):
Nothing in ``homeo/agent/`` may import from ``homeo/drive/``, and nothing here
may import from ``homeo/agent/``.
"""

from homeo.drive.auditor import (
    AuditReport,
    StepLedger,
    audit_step,
    inject_duplication_canary,
)
from homeo.drive.module import (
    DEFAULT_NEED_NAMES,
    DriveConfig,
    compute_drive,
    compute_drive_reward,
    is_viable,
    verify_telescoping_bound,
)

__all__ = [
    "AuditReport",
    "DEFAULT_NEED_NAMES",
    "DriveConfig",
    "StepLedger",
    "audit_step",
    "compute_drive",
    "compute_drive_reward",
    "inject_duplication_canary",
    "is_viable",
    "verify_telescoping_bound",
]
