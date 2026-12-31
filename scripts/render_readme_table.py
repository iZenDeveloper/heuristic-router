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


def _fmt_dist(d: dict[str, float]) -> str:
    return f"{d['cheap']:.1f}/{d['mid']:.1f}/{d['strong']:.1f}%"


def _fmt_row(label: str, split: str, m: dict[str, Any], loc: int | str) -> str:
    pass_pct = f"{m['quality_pass_rate'] * 100:.2f}%"
    sav_pct = f"{m['cost_savings_pct']:.2f}%"
    sla_str = f"{m['sla_violations']} ({m['sla_violation_rate'] * 100:.2f}%)"
    err_str = f"{m['err_violations']} ({m['err_violation_rate'] * 100:.2f}%)"
    fmid_gain = f"{m['gain_vs_filter_mid']:+.4f} `{_fmt_ci(m['gain_vs_filter_mid_ci95'])}`"
    fmid_cost = f"{m['cost_delta_vs_filter_mid_pct']:+.2f}% ({m['cost_ratio_vs_filter_mid']:.2f}x)"
    struct_gain = f"{m['gain_vs_structure_only']:+.4f} `{_fmt_ci(m['gain_vs_structure_only_ci95'])}`"
    struct_cost = f"{m['cost_delta_vs_structure_only_pct']:+.2f}%"
    u_dist = f"{_fmt_dist(m['unconstrained_tier_dist'])} (n={m['unconstrained_count']})"
    lat_str = f"{m['p95_latency_ms']:.4f} / {m['stress_800kb_ms']:.4f} ms"
    return (
        f"| {label} | `{split}` | `{m['avg_score']:.4f}` | `{m['filter_mid_baseline_score']:.4f}` "
        f"| {fmid_gain} | {fmid_cost} | `{m['structure_only_baseline_score']:.4f}` "
        f"| {struct_gain} ({struct_cost}) | `{pass_pct}` | `{sav_pct}` | `{u_dist}` "
        f"| `{sla_str}` | `{err_str}` | `{loc}` | `{lat_str}` |"
    )


def _resolve_round_metrics(
    round_obj: dict[str, Any],
) -> tuple[str, bool, int, dict[str, Any], dict[str, Any]]:
    sel = round_obj["selected"]
    name = str(sel.get("id") or sel.get("name"))
    kept = bool(sel.get("kept_previous", False))
    if "dev" in sel and "val" in sel:
        return name, kept, int(sel["loc"]), sel["dev"], sel["val"]
    for cand in round_obj["candidates"]:
        if (cand.get("id") or cand.get("name")) == name:
            return name, kept, int(cand["loc"]), cand["dev"], cand["val"]
    raise KeyError(f"Could not resolve metrics for selected candidate {name!r}")


def _validate_history_diffs(history: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    for rd in history.get("rounds", []):
        rnum = rd.get("round")
        for cand in rd.get("candidates", []):
            cid = cand.get("id") or cand.get("name")
            diff_txt = cand.get("diff_from_prev")
            if not isinstance(diff_txt, str) or not diff_txt.strip():
                missing.append(f"Round {rnum} candidate '{cid}' missing non-empty diff_from_prev")
    return missing


def render_block(history: dict[str, Any]) -> str:
    """Build exact Markdown tables and Key Takeaway strictly from runs/history.json."""
    lines: list[str] = [
        BEGIN_MARKER,
        "",
        "| Version | Split | Avg Score | Filter-Mid | Gain vs Filter-Mid (95% CI) | Cost vs Filter-Mid | Struct-Only (`r1_cand_c`) | Gain vs Struct-Only (Cost Δ) | Quality Pass | Cost Savings vs Strong | Unconstrained Dist (c/m/s%) | SLA Viol. | Error Viol. | LOC | Latency p95 / 800KB |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    b = history["baseline"]
    lines.append(_fmt_row("Naive Token Baseline", "dev", b["dev"], b["loc"]))
    lines.append(_fmt_row("Naive Token Baseline", "val", b["val"], b["loc"]))

    r1_dev: dict[str, Any] | None = None
    r1_val: dict[str, Any] | None = None
    for rd in history["rounds"]:
        rnum = rd["round"]
        cname, kept, loc, dev_m, val_m = _resolve_round_metrics(rd)
        if rnum == 1:
            r1_dev, r1_val = dev_m, val_m
        stage_tag = "Structure-Only" if cname.startswith("r1_") else "Bilingual EU"
        prefix = f"Round {rnum} (kept `{cname}`, {stage_tag})" if kept else f"Round {rnum} (`{cname}`, {stage_tag})"
        lines.append(_fmt_row(prefix, "dev", dev_m, loc))
        lines.append(_fmt_row(prefix, "val", val_m, loc))

    fa = history.get("final_audited")
    if fa:
        lines.append(_fmt_row(f"**Audited Final (`{fa['name']}`)**", "dev", fa["dev"], fa["loc"]))
        lines.append(_fmt_row(f"**Audited Final (`{fa['name']}`)**", "val", fa["val"], fa["loc"]))

    h = history.get("holdout")
    if h:
        run_num = int(h.get("run_number", 1))
        h_label = (
            f"**Blind Holdout (run #{run_num} on same v4 split)**"
            if run_num > 1
            else "**Blind Holdout (single final run)**"
        )
        decomp_title = (
            f"### Holdout Baseline Decomposition (`data/holdout.jsonl`, run #{run_num} on same v4 split)"
            if run_num > 1
            else "### Blind Holdout Baseline Decomposition (`data/holdout.jsonl`, single run)"
        )
        lines.append(_fmt_row(h_label, "holdout", h, h["loc"]))
        lines.extend(
            [
                "",
                decomp_title,
                "",
                "| Router / Baseline | Avg Score | Final Router Gain Over Row (95% CI) | Final Router Cost Δ Over Row | Notes |",
                "| :--- | :---: | :---: | :---: | :--- |",
                f"| `Filter-Mid Baseline` | `{h['filter_mid_baseline_score']:.4f}` | `{h['gain_vs_filter_mid']:+.4f}` `{_fmt_ci(h['gain_vs_filter_mid_ci95'])}` | `{h['cost_delta_vs_filter_mid_pct']:+.2f}% ({h['cost_ratio_vs_filter_mid']:.2f}x)` | Outage (`<=0.1`) + fixed SLA filter |",
                f"| `Structure-Only Baseline` (`r1_cand_c`) | `{h['structure_only_baseline_score']:.4f}` | `{h['gain_vs_structure_only']:+.4f}` `{_fmt_ci(h['gain_vs_structure_only_ci95'])}` | `{h['cost_delta_vs_structure_only_pct']:+.2f}%` | Metadata-only EU (no keywords, no `user_tier`) |",
                f"| **Final `router.py` (`{h['loc']}` LOC)** | **`{h['avg_score']:.4f}`** | — | — | `pass={h['quality_pass_rate'] * 100:.2f}%`, `tier={_fmt_dist(h['tier_dist'])}`, `unconstrained={_fmt_dist(h['unconstrained_tier_dist'])}` (`n={h['unconstrained_count']}/{h['n_records']}`), `err={h['err_violations']}`, `sla={h['sla_violations']}` |",
            ]
        )

    if fa and r1_dev and r1_val and h:
        d_m, v_m = fa["dev"], fa["val"]
        d_vs_r1 = d_m["avg_score"] - r1_dev["avg_score"]
        v_vs_r1 = v_m["avg_score"] - r1_val["avg_score"]
        lines.extend(
            [
                "",
                "### Key Takeaway (auto-generated from `runs/history.json`)",
                "",
                f"- **vs `Filter-Mid Baseline`**: `dev` `{d_m['gain_vs_filter_mid']:+.4f}` (`{_fmt_ci(d_m['gain_vs_filter_mid_ci95'])}`, cost `{d_m['cost_delta_vs_filter_mid_pct']:+.2f}%`), `val` `{v_m['gain_vs_filter_mid']:+.4f}` (`{_fmt_ci(v_m['gain_vs_filter_mid_ci95'])}`, cost `{v_m['cost_delta_vs_filter_mid_pct']:+.2f}%`), `holdout` **`{h['gain_vs_filter_mid']:+.4f}`** (`{_fmt_ci(h['gain_vs_filter_mid_ci95'])}`, cost `{h['cost_delta_vs_filter_mid_pct']:+.2f}%`).",
                f"- **vs strong `Structure-Only Baseline` (`r1_cand_c` in `eval.py`)**: `dev` `{d_m['gain_vs_structure_only']:+.4f}` (`{_fmt_ci(d_m['gain_vs_structure_only_ci95'])}`, cost `{d_m['cost_delta_vs_structure_only_pct']:+.2f}%`), `val` `{v_m['gain_vs_structure_only']:+.4f}` (`{_fmt_ci(v_m['gain_vs_structure_only_ci95'])}`, cost `{v_m['cost_delta_vs_structure_only_pct']:+.2f}%`), `holdout` **`{h['gain_vs_structure_only']:+.4f}`** (`{_fmt_ci(h['gain_vs_structure_only_ci95'])}`, cost **`{h['cost_delta_vs_structure_only_pct']:+.2f}%`**).",
                f"- **vs v4 Round 1 keyword-free winner (`r1_cand_c`, fitted on v4 `dev`)**: `dev` `{d_vs_r1:+.4f}` (`{r1_dev['avg_score']:.4f} -> {d_m['avg_score']:.4f}`), `val` `{v_vs_r1:+.4f}` (`{r1_val['avg_score']:.4f} -> {v_m['avg_score']:.4f}`).",
                f"- **Unconstrained routing share (no SLA/outage penalty)**: `cheap/mid/strong` = `{_fmt_dist(d_m['unconstrained_tier_dist'])}` (`dev`, `n={d_m['unconstrained_count']}/{d_m['n_records']}`), `{_fmt_dist(v_m['unconstrained_tier_dist'])}` (`val`, `n={v_m['unconstrained_count']}/{v_m['n_records']}`), `{_fmt_dist(h['unconstrained_tier_dist'])}` (`holdout`, `n={h['unconstrained_count']}/{h['n_records']}`).",
            ]
        )
        runs = history.get("holdout_runs", [])
        if len(runs) >= 2:
            r1, r2 = runs[0], runs[-1]
            lines.append(
                f"- **Holdout re-run transparency**: run #{r1['run_number']} (commit `{r1.get('commit', 'n/a')}`, `{r1['loc']}` LOC) scored `{r1['avg_score']:.4f}`; run #{r2['run_number']} (same v4 `seed=20270101` split, `{r2['loc']}` LOC, post-Round-4 layout fix) scored `{r2['avg_score']:.4f}`."
            )

    lines.append("")
    lines.append(
        "*Generated automatically by `python scripts/render_readme_table.py --write` from `runs/history.json`; verified in CI via `--check` and `scripts/verify_history_eval.py`.*"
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

    missing_diffs = _validate_history_diffs(history)
    if missing_diffs:
        print("Missing diff_from_prev entries in runs/history.json:\n" + "\n".join(missing_diffs), file=sys.stderr)
        sys.exit(1)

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
    print("README.md results table and candidate diffs match runs/history.json.")


if __name__ == "__main__":
    main()
