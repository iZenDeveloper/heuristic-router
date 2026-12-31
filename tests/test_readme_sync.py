"""Verify README.md results table stays strictly synchronized with runs/history.json."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_tables_match_history_json() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "render_readme_table.py"), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
