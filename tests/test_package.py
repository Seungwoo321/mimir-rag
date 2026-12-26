from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_skill_install_is_idempotent_and_preserves_different_content(tmp_path: Path):
    target = tmp_path / "skills" / "mimir-rag"
    command = [sys.executable, str(ROOT / "scripts/install_skill.py"), "--target", str(target)]
    first = subprocess.run(command, check=True, capture_output=True, text=True)
    assert "Installed skill" in first.stdout
    expected = (ROOT / "skills/mimir-rag/SKILL.md").read_bytes()
    assert (target / "SKILL.md").read_bytes() == expected
    second = subprocess.run(command, check=True, capture_output=True, text=True)
    assert "already installed" in second.stdout
    (target / "SKILL.md").write_text("User-authored skill; preserve me.")
    third = subprocess.run(command, capture_output=True, text=True)
    assert third.returncode == 2
    assert (target / "SKILL.md").read_text() == "User-authored skill; preserve me."


def test_skill_installer_rejects_symlink_target(tmp_path: Path):
    existing = tmp_path / "existing"
    existing.mkdir()
    target = tmp_path / "linked"
    target.symlink_to(existing, target_is_directory=True)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/install_skill.py"), "--target", str(target)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert list(existing.iterdir()) == []
