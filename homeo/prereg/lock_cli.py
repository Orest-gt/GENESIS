"""CLI utility to lock or verify JSON pre-registration files with SHA-256 records.

Usage:
    python -m homeo.prereg.lock_cli lock homeo/prereg/phase1a_prereg.json
    python -m homeo.prereg.lock_cli verify homeo/prereg/phase1a_prereg.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from homeo.prereg.lock import create_lock_record, save_lock_record, verify_lock_record


def _default_lock_path(prereg_path: Path) -> Path:
    return prereg_path.with_suffix(".lock.json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-registration SHA-256 lock tool")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_lock = sub.add_parser("lock", help="Create an immutable SHA-256 lock record")
    p_lock.add_argument("prereg", type=Path)
    p_lock.add_argument("--out", type=Path, default=None)
    p_lock.add_argument("--amendment-of", type=str, default=None)

    p_ver = sub.add_parser("verify", help="Verify a pre-registration file against its lock")
    p_ver.add_argument("prereg", type=Path)
    p_ver.add_argument("--lock", type=Path, default=None)

    args = parser.parse_args(argv)
    if args.cmd == "lock":
        lock_path = args.out or _default_lock_path(args.prereg)
        rec = create_lock_record(args.prereg, amendment_of=args.amendment_of)
        save_lock_record(rec, lock_path)
        print(f"Locked {args.prereg} -> {lock_path}")
        print(f"  canonical_sha256: {rec.canonical_sha256}")
        return 0

    lock_path = args.lock or _default_lock_path(args.prereg)
    ok = verify_lock_record(args.prereg, lock_path)
    print(f"Verify {args.prereg} against {lock_path}: {'OK' if ok else 'MISMATCH'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
