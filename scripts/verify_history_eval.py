"""Verify live eval.py deterministic metrics match runs/history.json."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
HISTORY_PATH = ROOT / "runs" / "history.json"

EXACT_FIELDS = (
    "n_records",
    "loc",
    "tier_counts",
    "unconstrained_count",
    "unconstrained_tier_counts",
    "sla_violations",
    "err_violations",
)
FLOAT_FIELDS = (
    "avg_score",
    "filter_mid_baseline_score",
    "gain_vs_filter_mid",
    "cost_delta_vs_filter_mid_pct",
    "structure_only_baseline_score",
    "gain_vs_structure_only",
    "cost_delta_vs_structure_only_pct",
    "quality_pass_rate",
    "cost_savings_pct",
)
FLOAT_TOL = 1e-5


def _expected_for_split(history: dict[str, Any], split: str) -> dict[str, Any]:
    if split == "holdout":
        if not history.get("holdout"):
            raise KeyError("runs/history.json missing 'holdout' entry")
        return history["holdout"]
    if history.get("final_audited"):
        return history["final_audited"][split]
    return history["rounds"][-1]["selected"][split]


def _compare_split(split: str, expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in EXACT_FIELDS:
        if expected.get(key) != actual.get(key):
            errors.append(f"[{split}] {key}: expected={expected.get(key)!r} != actual={actual.get(key)!r}")
    for key in FLOAT_FIELDS:
        ev = float(expected[key])
        av = float(actual[key])
        if abs(ev - av) > FLOAT_TOL:
            errors.append(f"[{split}] {key}: expected={ev} != actual={av} (diff={av - ev:+.6f})")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify live eval.py outputs match runs/history.json.")
    parser.add_argument(
        "--splits",
        default="dev,val,holdout",
        help="Comma-separated splits to check (default: dev,val,holdout)",
    )
    args = parser.parse_args()

    history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    all_errors: list[str] = []

    for split in splits:
        if split not in ("dev", "val", "holdout"):
            raise ValueError(f"Unsupported split: {split}")
        expected = _expected_for_split(history, split)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "eval.py"), "--split", split, "--router", str(ROOT / "router.py"), "--json"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            all_errors.append(f"[{split}] eval.py exited {proc.returncode}: {proc.stdout} {proc.stderr}")
            continue
        actual = json.loads(proc.stdout)
        errs = _compare_split(split, expected, actual)
        if errs:
            all_errors.extend(errs)
        else:
            print(
                f"[{split}] OK: avg_score={actual['avg_score']:.4f}, "
                f"fmid={actual['filter_mid_baseline_score']:.4f}, "
                f"struct={actual['structure_only_baseline_score']:.4f}, "
                f"sla={actual['sla_violations']}, err={actual['err_violations']}"
            )

    if all_errors:
        print("History evaluation mismatch detected:\n" + "\n".join(all_errors), file=sys.stderr)
        sys.exit(1)
    print(f"Verified live eval.py outputs match runs/history.json for splits: {', '.join(splits)}.")


if __name__ == "__main__":
    main()
