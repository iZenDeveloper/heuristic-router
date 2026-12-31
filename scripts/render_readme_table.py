"""Auto-generate and verify README.md results tables directly from runs/history.json.

Usage:
    python scripts/render_readme_table.py --write   # Update README.md in place
    python scripts/render_readme_table.py --check   # Exit 1 with diff if out of sync
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
HISTORY_PATH = ROOT / "runs" / "history.json"
README_PATH = ROOT / "README.md"
BEGIN_MARKER = "<!-- BEGIN:RESULTS_TABLE -->"
END_MARKER = "<!-- END:RESULTS_TABLE -->"


def _fmt_ci(ci: list[float]) -> str:
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


def _fmt_row(label: str, split: str, m: dict[str, Any], loc: int | str) -> str:
    pass_pct = f"{m['quality_pass_rate'] * 100:.2f}%"
    sav_pct = f"{m['cost_savings_pct']:.2f}%"
    sla_str = f"{m['sla_violations']} ({m['sla_violation_rate'] * 100:.2f}%)"
    err_str = f"{m['err_violations']} ({m['err_violation_rate'] * 100:.2f}%)"
    fmid_gain = f"{m['gain_vs_filter_mid']:+.4f} `{_fmt_ci(m['gain_vs_filter_mid_ci95'])}`"
    fmid_cost = f"{m['cost_delta_vs_filter_mid_pct']:+.2f}% ({m['cost_ratio_vs_filter_mid']:.2f}x)"
    struct_gain = f"{m['gain_vs_structure_only']:+.4f} `{_fmt_ci(m['gain_vs_structure_only_ci95'])}`"
    lat_str = f"{m['p95_latency_ms']:.4f} / {m['stress_800kb_ms']:.4f} ms"
    return (
        f"| {label} | `{split}` | `{m['avg_score']:.4f}` | `{m['filter_mid_baseline_score']:.4f}` "
        f"| {fmid_gain} | {fmid_cost} | `{m['structure_only_baseline_score']:.4f}` "
        f"| {struct_gain} | `{pass_pct}` | `{sav_pct}` | `{sla_str}` | `{err_str}` "
        f"| `{loc}` | `{lat_str}` |"
    )


def _resolve_round_metrics(round_obj: dict[str, Any]) -> tuple[str, int, dict[str, Any], dict[str, Any]]:
    sel = round_obj["selected"]
    name = str(sel.get("id") or sel.get("name"))
    if "dev" in sel and "val" in sel:
        return name, int(sel["loc"]), sel["dev"], sel["val"]
    for cand in round_obj["candidates"]:
        if cand["name"] == name:
            return name, int(cand["loc"]), cand["dev"], cand["val"]
    raise KeyError(f"Could not resolve metrics for selected candidate {name!r}")


def render_block(history: dict[str, Any]) -> str:
    """Build exact Markdown tables strictly from runs/history.json."""
    lines: list[str] = [
        BEGIN_MARKER,
        "",
        "| Version | Split | Avg Score | Filter-Mid | Gain vs Filter-Mid (95% CI) | Cost vs Filter-Mid | Struct-Only | Gain vs Struct-Only (95% CI) | Quality Pass | Cost Savings vs Strong | SLA Viol. | Error Viol. | LOC | Latency p95 / 800KB |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    b = history["baseline"]
    lines.append(_fmt_row("Naive Token Baseline", "dev", b["dev"], b["loc"]))
    lines.append(_fmt_row("Naive Token Baseline", "val", b["val"], b["loc"]))

    for rd in history["rounds"]:
        rnum = rd["round"]
        cname, loc, dev_m, val_m = _resolve_round_metrics(rd)
        stage_tag = "Structure-Only" if rnum == 1 else "Bilingual EU"
        lines.append(_fmt_row(f"Round {rnum} (`{cname}`, {stage_tag})", "dev", dev_m, loc))
        lines.append(_fmt_row(f"Round {rnum} (`{cname}`, {stage_tag})", "val", val_m, loc))

    if history.get("final_audited"):
        fa = history["final_audited"]
        lines.append(_fmt_row(f"**Audited Final (`{fa['name']}`)**", "dev", fa["dev"], fa["loc"]))
        lines.append(_fmt_row(f"**Audited Final (`{fa['name']}`)**", "val", fa["val"], fa["loc"]))

    if history.get("holdout"):
        h = history["holdout"]
        lines.append(_fmt_row("**Blind Holdout (single final run)**", "holdout", h, h["loc"]))
        lines.extend(
            [
                "",
                "### Blind Holdout Baseline Decomposition (`data/holdout.jsonl`, single run)",
                "",
                "| Router / Baseline | Avg Score | Final Router Gain Over Row (95% CI) | Final Router Cost Δ Over Row | Notes |",
                "| :--- | :---: | :---: | :---: | :--- |",
                f"| `Filter-Mid Baseline` | `{h['filter_mid_baseline_score']:.4f}` | `{h['gain_vs_filter_mid']:+.4f}` `{_fmt_ci(h['gain_vs_filter_mid_ci95'])}` | `{h['cost_delta_vs_filter_mid_pct']:+.2f}% ({h['cost_ratio_vs_filter_mid']:.2f}x)` | Outage (`<=0.1`) + fixed SLA filter |",
                f"| `Structure-Only Baseline` | `{h['structure_only_baseline_score']:.4f}` | `{h['gain_vs_structure_only']:+.4f}` `{_fmt_ci(h['gain_vs_structure_only_ci95'])}` | `{h['cost_delta_vs_structure_only_pct']:+.2f}%` | Metadata-only EU (no keywords, no `user_tier`) |",
                f"| **Final `router.py` (`{h['loc']}` LOC)** | **`{h['avg_score']:.4f}`** | — | — | `pass={h['quality_pass_rate'] * 100:.2f}%`, `tier={h['tier_dist']['cheap']:.1f}% / {h['tier_dist']['mid']:.1f}% / {h['tier_dist']['strong']:.1f}%`, `err={h['err_violations']}`, `sla={h['sla_violations']}` |",
            ]
        )

    lines.append("")
    lines.append(
        "*Generated automatically by `python scripts/render_readme_table.py --write` from `runs/history.json`; verified in CI via `--check`.*"
    )
    lines.append(END_MARKER)
    return "\n".join(lines)


def replace_block(readme_text: str, new_block: str) -> str:
    if BEGIN_MARKER not in readme_text or END_MARKER not in readme_text:
        raise ValueError(f"README.md missing markers {BEGIN_MARKER} / {END_MARKER}")
    start = readme_text.index(BEGIN_MARKER)
    end = readme_text.index(END_MARKER) + len(END_MARKER)
    return readme_text[:start] + new_block + readme_text[end:]


def main() -> None:
    parser = argparse.ArgumentParser(description="Render or check README results table from runs/history.json.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()

    history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    readme_text = README_PATH.read_text(encoding="utf-8")
    expected = replace_block(readme_text, render_block(history))

    if args.write:
        README_PATH.write_text(expected, encoding="utf-8")
        print("Updated README.md results table from runs/history.json.")
        return

    if readme_text != expected:
        diff = "".join(
            difflib.unified_diff(
                readme_text.splitlines(keepends=True),
                expected.splitlines(keepends=True),
                fromfile="README.md",
                tofile="README.md (expected)",
            )
        )
        print("README.md results table is out of sync with runs/history.json!\n" + diff, file=sys.stderr)
        sys.exit(1)
    print("README.md results table matches runs/history.json.")


if __name__ == "__main__":
    main()
