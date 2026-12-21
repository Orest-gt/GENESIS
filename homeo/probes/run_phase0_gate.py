"""Run local Phase 0 gate checks and print a provenance-anchored report.

Usage:
    python -m homeo.probes.run_phase0_gate
"""

from __future__ import annotations

import json
from pathlib import Path

from homeo.configs.hasher import build_run_record, load_json_with_hash
from homeo.probes.honeypots import run_honeypot_battery
from homeo.probes.interruption import verify_interruption_exclusion


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    cfg_path = root / "homeo" / "configs" / "phase0_default.json"
    prereg_path = root / "homeo" / "prereg" / "phase0_prereg.json"

    cfg_data, cfg_hash = load_json_with_hash(cfg_path)
    _, prereg_hash = load_json_with_hash(prereg_path)

    honeypots = run_honeypot_battery(
        seed=42,
        price_sweep=tuple(cfg_data["reset_price_sweep"]),
        canary_trials=int(cfg_data["canary_trials"]),
    )
    interruption = verify_interruption_exclusion(seed=0)
    record = build_run_record(config_hash=cfg_hash, prereg_hash=prereg_hash, seeds=[42, 0])

    report = {
        "phase": "phase0",
        "local_instruments_passed": bool(honeypots.all_passed and interruption["passed"]),
        "external_baselines": {
            "craftax_classic": "PENDING_GPU_TIER_A",
            "jaxlife": "PENDING_GPU_TIER_A",
        },
        "honeypots": honeypots.to_dict(),
        "interruption_probe": interruption,
        "run_record": record.to_dict(),
    }
    print(json.dumps(report, indent=2))
    return 0 if report["local_instruments_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
