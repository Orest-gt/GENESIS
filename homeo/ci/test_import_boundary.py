"""CI test: Strict import boundary between homeo/agent/ and homeo/drive/ (Spec Part 3.1 & 7)."""

import ast
from pathlib import Path

HOMEO_ROOT = Path(__file__).resolve().parents[1]


def _imported_modules(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                found.add(node.module)
    return found


def test_agent_never_imports_drive_or_world() -> None:
    agent_dir = HOMEO_ROOT / "agent"
    forbidden_prefixes = ("homeo.drive", "homeo.world", "drive", "world")
    violations: list[str] = []

    for py_file in sorted(agent_dir.rglob("*.py")):
        for mod in _imported_modules(py_file):
            if mod == "homeo.drive" or mod.startswith(forbidden_prefixes):
                violations.append(f"{py_file.relative_to(HOMEO_ROOT)} imports {mod}")

    assert not violations, "Import boundary violated:\n" + "\n".join(violations)


def test_drive_never_imports_agent_or_world() -> None:
    drive_dir = HOMEO_ROOT / "drive"
    forbidden_prefixes = ("homeo.agent", "homeo.world", "agent", "world")
    violations: list[str] = []

    for py_file in sorted(drive_dir.rglob("*.py")):
        for mod in _imported_modules(py_file):
            if mod.startswith(forbidden_prefixes):
                violations.append(f"{py_file.relative_to(HOMEO_ROOT)} imports {mod}")

    assert not violations, "Drive immutability boundary violated:\n" + "\n".join(violations)
