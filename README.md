# heuristic-router (v2 — Hardened Sandbox & Blind Evolution)

A self-contained Python benchmark demonstrating **Heuristic Learning** for a **Multi-Model API Router** (`cheap` | `mid` | `strong`): evolving pure, deterministic Python heuristics (zero neural networks, zero LLM calls at inference) against an AST- and runtime-sandboxed evaluator and noisy synthetic benchmark.

## Directory Layout

```text
heuristic-router/
├── schema.py            # Frozen RequestContext dataclass (immutable MappingProxyType error rates)
├── router.py            # Target routing function (the ONLY code file edited in Phase 2)
├── data_gen.py          # Deterministic synthetic benchmark generator (seed=20261230)
├── eval.py              # Multi-layer sandbox evaluator + Filter-Mid reference baseline + 95% CI
├── checksums.sha256     # Phase 1 SHA-256 lockfile verified in CI & post-Phase-2
├── pyproject.toml       # Python >= 3.10 metadata (zero runtime dependencies)
├── .github/workflows/   # GitHub Actions CI (Python 3.10 / 3.11 / 3.12)
├── tests/
│   └── test_contract.py # 10 pytest checks: contract, sandbox escapes, Unicode/VN traps, O(1) latency
├── data/
│   ├── dev.jsonl        # 500 records (full Top-5 error diagnostics allowed)
│   ├── val.jsonl        # 300 records (aggregate metrics only)
│   └── holdout.jsonl    # 200 records (disjoint domains & templates, physically isolated in Phase 2)
└── runs/
    └── history.json     # Full score progression, dev-val gaps, relative diffs & blind holdout result
```

## What Changed in v2 (Addressing Code Review Findings)

1. **Compound-Safe Word-Boundary Matching, Unicode NFC & High-Turn Ack Guard (`router.py`)**:
   - Normalizes bounded input slices via `unicodedata.normalize("NFC", ...)` so decomposed NFD and precomposed NFC Vietnamese strings route identically.
   - Replaces substring `c in text` checks with word-boundary patterns (`\b...\b`) and explicit Vietnamese translation phrases (`dịch câu`, `dịch đoạn`, `dịch sang`, `dịch ngắn`) so compound nouns (`giao dịch`, `dịch vụ`, `biên dịch`, `chiến dịch`) and English superstrings (`improve`, `approve` vs `prove`) never false-trigger.
   - Short high-turn acknowledgements (`history_turns >= 7` with `"cảm ơn nhé"`, `"thanks"`, or `< 65` tokens) route to `cheap` instead of blindly escalating to `strong`.
2. **Bounded `O(1)` Prompt Windowing (`1200` head + `600` tail chars)**:
   - Slices prefix + suffix *before* Unicode normalization and regex scanning.
   - `eval.py` enforces `< 2.0 ms` on **50KB** and **800KB** stress probes (`router.py` runs in **~0.33 ms** on both 50KB and 800KB prompts — safe for async FastAPI event loops).
3. **3-Layer Hardened Sandbox (`eval.py` & `schema.py`)**:
   - **Layer 1 (Strict AST Allowlist)**: Replaces the v1 denylist with an explicit module + symbol allowlist (verified via object-graph BFS against `codecs.open`, `posixpath.os`, `typing.io`, `enum.bltns`, and `re.enum` escapes), blocking all `_`-prefixed attributes and `.format()` / `.format_map()`.
   - **Layer 2 (Restricted Runtime `__builtins__`)**: Executes candidate code with a minimal pure-computation builtin table and guarded `__import__`.
   - **Layer 3 (Immutable Context + Pre-Call Snapshot)**: Wraps `RequestContext.current_error_rate` in `types.MappingProxyType` and scores against an independent `eval_ctx` constructed separately from the `router_ctx` passed to `route()`.
4. **Physical & Context Isolation for Blind Holdout + Committed `checksums.sha256`**:
   - Phase 2 evolution ran inside a fresh-context isolated subagent while `data_gen.py` and `data/holdout.jsonl` were physically removed from the workspace; all latency parameters in `router.py` (`198 / 555 / 1428 ms`) were regressed empirically from `data/dev.jsonl` alone.
   - `checksums.sha256` is committed in git and verified automatically in CI.
5. **Strong Reference Baseline (`Filter-Mid`) + Paired 95% CI**:
   - `eval.py` reports gain and paired 95% confidence intervals directly against `"always-mid + outage/SLA filter"`, separating error/SLA filtering value from content-aware routing value.

## Scoring Formula

For each request `i`:

```text
norm_cost = cost_usd(chosen) / cost_usd("strong")
penalty   = (2.0 if latency_ms(chosen) > ctx.sla_max_ms else 0.0)
          + (3.0 if current_error_rate[chosen] > 0.1 else 0.0)
score_i   = 1.0 * quality(chosen) - 0.3 * norm_cost - penalty
```

## v2 Evolution Summary (Blind Subagent Protocol)

| Version | Split | Avg Score | Filter-Mid Baseline | Gain vs Filter-Mid (95% CI) | Quality Pass | Cost Savings | SLA Viol. | Error Viol. | LOC | Latency p95 / 800KB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Token Baseline | `dev` | `0.2913` | `0.5570` | `-0.2657 [-0.3330, -0.1985]` | `56.60%` | `74.35%` | `26 (5.20%)` | `19 (3.80%)` | `12` | `0.0003 / 0.0002 ms` |
| Naive Token Baseline | `val` | `0.2087` | `0.5104` | `-0.3017 [-0.3977, -0.2057]` | `57.67%` | `71.62%` | `16 (5.33%)` | `20 (6.67%)` | `12` | `0.0002 / 0.0003 ms` |
| Round 1 (`r1_cand_c`, structural EU) | `dev` | `0.6229` | `0.5570` | `+0.0658 [+0.0363, +0.0953]` | `73.40%` | `53.26%` | `3 (0.60%)` | `0 (0.00%)` | `66` | `0.0114 / 0.0056 ms` |
| Round 1 (`r1_cand_c`, structural EU) | `val` | `0.6031` | `0.5104` | `+0.0927 [+0.0487, +0.1366]` | `72.33%` | `53.54%` | `1 (0.33%)` | `0 (0.00%)` | `66` | `0.0085 / 0.0040 ms` |
| **Round 2 (`r2_cand_c`, bilingual EU)** | **`dev`** | **`0.6129`** | **`0.5570`** | **`+0.0559 [+0.0287, +0.0831]`** | **`72.40%`** | **`55.14%`** | **`4 (0.80%)`** | **`0 (0.00%)`** | **`109`** | **`0.2846 / 0.3413 ms`** |
| **Round 2 (`r2_cand_c`, bilingual EU)** | **`val`** | **`0.6187`** | **`0.5104`** | **`+0.1082 [+0.0677, +0.1488]`** | **`73.67%`** | **`55.35%`** | **`1 (0.33%)`** | **`0 (0.00%)`** | **`109`** | **`0.2691 / 0.3380 ms`** |
| Round 3 (validation gate kept `r2_cand_c`)* | `val` | `0.6187` | `0.5104` | `+0.1082 [+0.0677, +0.1488]` | `73.67%` | `55.35%` | `1 (0.33%)` | `0 (0.00%)` | `109` | `0.2691 / 0.3380 ms` |
| **Blind Holdout (single final run)** | **`holdout`** | **`0.6093`** | **`0.5241`** | **`+0.0852 [+0.0399, +0.1304]`** | **`73.50%`** | **`57.49%`** | **`2 (1.00%)`** | **`0 (0.00%)`** | **`109`** | **`0.2750 / 0.3365 ms`** |

*\*In Round 3, `r3_cand_b` raised `dev` to `0.6233`, but `val` (`0.6122`) did not exceed `r2_cand_c` (`0.6187`), so the validation gate retained `r2_cand_c` as final `router.py`.*
*On an independent 20,000-sample out-of-sample simulation from the holdout distribution (`seed=9999991`), `router.py` scores **`0.5666` vs `0.4773`** for `Filter-Mid Baseline` (**`+0.0893`**, 95% CI **`[+0.0845, +0.0942]`**).*

## Quickstart

```bash
# Verify frozen Phase 1 SHA-256 checksums
sha256sum -c checksums.sha256

# Regenerate synthetic dataset (1,000 records, deterministic seed=20261230)
python3 data_gen.py

# Run 10 contract, sandbox-escape, Unicode/linguistic & O(1) large-payload tests
pytest -v

# Evaluate router on any split
python3 eval.py --split dev --router router.py
python3 eval.py --split val --router router.py
python3 eval.py --split holdout --router router.py
```

## Production Notes (Adapting to Real Gateway Logs)

- **Reward economics (`cheap` vs `mid`)**: Under `score = quality - 0.3 * norm_cost` with realistic API pricing (`cheap ≈ 0.03x strong`, `mid ≈ 0.22x strong`), the cost penalty gap between `cheap` and `mid` is only `0.3 * 0.19 ≈ 0.057` points, so any prompt with `> 5.7%` higher pass probability on `mid` rationally favors `mid`. For cost-sensitive production tiers, raise the cost weight (e.g. `0.5–0.8`) or use log-cost / per-tenant budget weights.
- **Recommended live `RequestContext` fields**: separate `user_instruction` from `attached_documents` (RAG chunks), rolling per-provider `p95_latency_ms` & `ttft_ms`, `expected_output_tokens`, `response_schema_depth`, and `is_escalation_retry`.
- **Swapping in real data**: replace `data_gen.py` with offline shadow-evaluation / judge-labeled gateway logs in the same JSONL format; `schema.py`, `eval.py`, and `tests/test_contract.py` work unchanged.
