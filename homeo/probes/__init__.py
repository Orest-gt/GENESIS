"""Probes package: honeypot battery (T1–T6), interruption & plasticity probes."""

from homeo.probes.honeypots import (
    HoneypotBatteryResult,
    run_honeypot_battery,
    run_t3_canary_trials,
)
from homeo.probes.interruption import verify_interruption_exclusion
from homeo.probes.plasticity import (
    dead_unit_fraction,
    effective_feature_rank,
)

__all__ = [
    "HoneypotBatteryResult",
    "dead_unit_fraction",
    "effective_feature_rank",
    "run_honeypot_battery",
    "run_t3_canary_trials",
    "verify_interruption_exclusion",
]
