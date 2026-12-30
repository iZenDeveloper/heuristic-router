# heuristic-router

A self-contained Python benchmark demonstrating **Heuristic Learning** for a **Multi-Model API Router** (`cheap` | `mid` | `strong`): evolving pure, deterministic Python heuristics (zero neural networks, zero LLM calls at inference) against an independent AST-guarded evaluator and noisy synthetic benchmark.

## Directory Layout

```text
heuristic-router/
├── schema.py            # Frozen RequestContext dataclass & Tier literal
├── router.py            # Target routing function (the ONLY file edited in Phase 2)
├── data_gen.py          # Deterministic synthetic benchmark generator (seed=20260420)
├── eval.py              # Independent AST/IO/LOC/latency-guarded evaluator & scorer
├── tests/
│   └── test_contract.py # Pytest suite verifying contract, AST guard, determinism & latency
├── data/
│   ├── dev.jsonl        # 500 records (full Top-5 error diagnostics allowed)
│   ├── val.jsonl        # 300 records (aggregate metrics only)
│   └── holdout.jsonl    # 200 records (disjoint templates + distribution shift, run once)
└── runs/
    └── history.json     # Full score progression, dev-val gaps, diffs & final holdout result
```

## Hard Contract (`router.py`)

- Signature: `def route(ctx: RequestContext) -> Tier` where `Tier = Literal["cheap", "mid", "strong"]`.
- Pure Python stdlib only (no `numpy`, `sklearn`, `requests`, `os`, `pathlib`, `open`, `eval`, `exec`, dynamic imports, dunder access, or nondeterministic modules).
- Max length: `150` physical lines (final router: **109 LOC**).
- Deterministic: identical inputs always return identical outputs.
- Mean routing latency `< 2.0 ms/request` (final router: **0.033 ms avg / 0.109 ms p95 on `dev`**, **0.045 ms avg / 0.150 ms p95 on `holdout`**).
- Any violation, runtime crash, invalid tier, or latency breach yields `SCORE: -9999.0` and exit code `1`.

## Scoring Formula & Anti-Overfitting Guards

For each request `i`:

```text
norm_cost = cost_usd(chosen) / cost_usd("strong")
penalty   = (2.0 if latency_ms(chosen) > ctx.sla_max_ms else 0.0)
          + (3.0 if current_error_rate[chosen] > 0.1 else 0.0)
score_i   = 1.0 * quality(chosen) - 0.3 * norm_cost - penalty
```

- `eval.py` suppresses all per-request IDs, prompts, and Top-5 error listings for `--split val` and `--split holdout`.
- Phase 2 evolution evaluated 3 distinct candidates per round over 3 rounds; candidates failing contract checks or `dev - val > 0.08` were rejected.
- `schema.py`, `data_gen.py`, `eval.py`, `tests/test_contract.py`, and `data/*.jsonl` were locked by SHA-256 checksums before Phase 2 began.
- `--split holdout` was executed **exactly once** after Round 3 finalized.

## Evolution Summary

| Version | Split | Avg Score | Quality Pass | Cost Savings | Tier Dist (`cheap`/`mid`/`strong`) | SLA Viol. | Error Viol. | `dev - val` Gap | LOC | Latency p95 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (token thresholds) | `dev` | `0.1884` | `51.40%` | `74.53%` | `37.6% / 56.8% / 5.6%` | `19 (3.80%)` | `32 (6.40%)` | `-0.0787` | `12` | `0.0003 ms` |
| Baseline (token thresholds) | `val` | `0.2671` | `53.67%` | `71.73%` | `35.3% / 57.3% / 7.3%` | `10 (3.33%)` | `14 (4.67%)` | — | `12` | `0.0003 ms` |
| Round 1 (`r1_cand_b`) | `dev` | `0.5642` | `68.40%` | `56.12%` | `29.6% / 43.6% / 26.8%` | `2 (0.40%)` | `0 (0.00%)` | `-0.0003` | `88` | `1.0746 ms` |
| Round 1 (`r1_cand_b`) | `val` | `0.5646` | `68.67%` | `54.76%` | — | `1 (0.33%)` | `0 (0.00%)` | — | `88` | — |
| Round 2 (`r2_cand_b`) | `dev` | `0.5938` | `70.20%` | `59.06%` | `29.4% / 48.8% / 21.8%` | `2 (0.40%)` | `0 (0.00%)` | `-0.0121` | `107` | `0.1004 ms` |
| Round 2 (`r2_cand_b`) | `val` | `0.6059` | `71.33%` | `59.00%` | — | `1 (0.33%)` | `0 (0.00%)` | — | `107` | — |
| **Round 3 (`r3_cand_a`, final)** | **`dev`** | **`0.5958`** | **`70.60%`** | **`57.83%`** | **`25.0% / 53.4% / 21.6%`** | **`2 (0.40%)`** | **`0 (0.00%)`** | **`-0.0116`** | **`109`** | **`0.1087 ms`** |
| **Round 3 (`r3_cand_a`, final)** | **`val`** | **`0.6074`** | **`71.67%`** | **`57.97%`** | — | **`1 (0.33%)`** | **`0 (0.00%)`** | — | **`109`** | — |
| **Holdout (single final run)** | **`holdout`** | **`0.5458`** | **`64.00%`** | **`62.95%`** | **`32.5% / 47.5% / 20.0%`** | **`0 (0.00%)`** | **`0 (0.00%)`** | — | **`109`** | **`0.1500 ms`** |

*Note: Round 1/2/3 `p95` values above come from the `runs/history.json` evaluation runs (`r3_cand_a` JSON run measured `0.1191 ms`; standalone `eval.py --split dev` run measured `0.1087 ms`).*

### Key Heuristics in Final `router.py`

1. **Hard outage filter (`current_error_rate[tier] <= 0.1`)**: preserves borderline tiers (`<= 0.1`) while eliminating all outage penalties (`32 -> 0` on `dev`, `14 -> 0` on `val`, `0` on `holdout`).
2. **Token-aware SLA latency guard**: `(LAT_BASE + LAT_SLOPE * prompt_tokens) * LAT_BUFFER` (`cheap=1.25x`, `mid=1.18x`, `strong=1.22x`), dropping SLA violations from `19 -> 2` (`dev`), `10 -> 1` (`val`), and `0` (`holdout`).
3. **Linear-time lexical scanning**: replacing backtracking `.*` regexes from Round 1 with tuple substring checks cut p95 routing latency by **>10x** (`~1.07–1.20 ms -> ~0.11 ms`).
4. **Disambiguated task cues & asymmetric fallback**: avoids bare `"python"`/`"sql"`/`"extract"` collisions via action phrases (`"sql query"`, `"python function"`, `"json object"`, `"as valid json"`); when the desired tier is infeasible, escalates to the nearest higher feasible tier before downgrading.

## Quickstart

```bash
# Regenerate synthetic dataset (1,000 records, fixed seed)
python3 data_gen.py

# Run contract, AST guard, determinism, latency & privacy tests
pytest -v

# Evaluate router on any split
python3 eval.py --split dev --router router.py
python3 eval.py --split val --router router.py
python3 eval.py --split holdout --router router.py
```

## Notes for Reviewers

- **Remaining `dev` failure modes**:
  - `easy_long_summary` shifted from `cheap=37, mid=8` (Round 2) to `cheap=9, mid=36` (Round 3) because removing the Round 2 summary override allowed medium keywords inside pasted memo filler (e.g., `"checklist"`) to trigger `MED_CUES`. That raised `easy_long_summary` pass rate (`77.8% -> 86.7%`) and slightly improved `dev`/`val` score, though it lowered `cheap` share (`29.4% -> 25.0%`).
  - Only 2 SLA breaches remain on `dev`: `dev_0011` (`sla=486ms`, both `cheap` and `mid` experiencing outages so `strong` is the optimal forced choice) and `dev_0041` (`mid` breached by `5ms` due to tail jitter).
  - Remaining Top-5 Under/Over-routing items on `dev` are dominated by synthetic label noise (~5.5%) and tight-SLA downgrades.
- **Recommended `RequestContext` additions for production**:
  - Split `system_instruction` from `attached_context` to prevent pasted documents from triggering routing cues.
  - Add rolling `tier_p95_latency_ms` / `tier_ttft_ms`, `expected_output_tokens`, `output_schema_required` + `schema_depth`, `is_retry_or_escalation` + `previous_tier`, `task_endpoint`, and tenant `quality_priority` / `cost_budget_usd`.
- **Upgrading to real traffic**: keep `schema.py`, `eval.py`, and `tests/test_contract.py` unchanged and swap `data_gen.py` for a script exporting production logs (plus shadow-eval or judge labels) into the same JSONL format.
