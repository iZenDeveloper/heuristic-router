# heuristic-router (v4 — Subprocess Sandbox, Instruction Isolation & Blind Holdout)

A self-contained Python benchmark demonstrating **Heuristic Learning** for a **Multi-Model API Router** (`cheap` | `mid` | `strong`): evolving pure, deterministic Python heuristics (zero neural networks, zero LLM calls at inference) against a subprocess-isolated evaluator and noisy synthetic benchmark.

## Giới hạn

Các điểm số trong README đo trên dữ liệu tổng hợp. Trên 8.268 câu hỏi thật
của RouterArena, router đưa 97% câu vào `mid` và chỉ hơn chọn ngẫu nhiên cùng
tỷ lệ tier 0,07 điểm phần trăm (CI 95%: -0,02 đến 0,17).
Chưa nên dùng phần chọn tier theo nội dung cho production.

## Directory Layout

```text
heuristic-router/
├── schema.py                   # Frozen RequestContext dataclass (MappingProxyType error rates)
├── router.py                   # Target routing function (the ONLY code file evolved in Phase 2)
├── data_gen.py                 # Deterministic synthetic benchmark generator (seed=20270101)
├── eval.py                     # Subprocess-isolated evaluator + Filter-Mid & r1_cand_c baselines
├── scripts/
│   ├── render_readme_table.py  # Auto-generates & verifies README tables/takeaways from history.json
│   └── verify_history_eval.py  # Verifies live eval.py scores match runs/history.json in CI
├── checksums.sha256            # Phase 1 SHA-256 lockfile verified in CI
├── pyproject.toml              # Python >= 3.10 metadata (zero runtime dependencies)
├── .github/workflows/ci.yml    # GitHub Actions CI (Python 3.10 / 3.11 / 3.12)
├── tests/
│   ├── test_contract.py          # Contract, sandbox exploits, timeout, ack, doc-split & O(1) tests
│   ├── test_invariants.py        # Intentional user_tier invariance tests
│   ├── test_layout_invariance.py # Round-4 multi-paragraph & 4-layout invariance tests (dev/val)
│   └── test_readme_sync.py       # Verifies README tables & candidate diffs match runs/history.json
├── data/
│   ├── dev.jsonl                 # 500 records (full Top-5 error diagnostics allowed)
│   ├── val.jsonl                 # 300 records (aggregate metrics only)
│   └── holdout.jsonl             # 200 records (fresh unseen domains, physically isolated in Phase 2)
└── runs/
    └── history.json              # Full metrics, dev-val gaps, candidate diffs & holdout runs
```

## Security & Robustness Architecture (Rounds 1–4 Review Hardening)

1. **OS-Level Subprocess Sandbox with Real `select()` Timeout**:
   - `router.py` runs inside a dedicated `python -I` child process in an empty temporary cwd with `resource.setrlimit(RLIMIT_NOFILE, (0, 0))` (and best-effort `RLIMIT_NPROC=(0, 0)`) applied *before* compiling or executing router code. Only `RequestContext` dicts cross unbuffered binary stdin/stdout pipes; the worker never sees `ground_truth`, `eval.py`, or any `data/` path.
   - Pipe reads use `select.select()` + `os.read()` with a monotonic deadline (`--timeout`, default `15.0s`), immediately killing hung routers (e.g. `while True: pass`).
   - Defense-in-depth AST allowlist bans `operator`, `string`, `re.compile`, frame/generator attributes (`gi_frame`, `cr_frame`, `ag_frame`, `tb_frame`, `f_back`, `f_globals`, `f_locals`, `f_builtins`, `from_dict`), all attribute assignments/deletions, private attrs, and `.format()`.
2. **Inverted Allowlist-Residual `is_ack` (No Verb Denylist)**:
   - `_is_pure_ack()` runs against the full normalized prompt (`len(raw) <= 220`) and strips only explicit gratitude/closing phrases and politeness particles plus whitespace/punctuation; if **any** residual token remains, the message is **not** an acknowledgement and cannot shortcut to `cheap`.
   - Short high-turn messages with real tasks (`medium_high_turn_short`, `hard_high_turn_short`) are explicitly modeled in `data_gen.py` (`seed=20270101`).
3. **Layout-Invariant Instruction Extraction & Multi-Signal Short-Prompt Rule**:
   - Slices a bounded `O(1)` head+tail window (`raw[:2000] + "\n\n" + raw[-1200:]` when `len(raw) > 3200`), splits paragraphs on blank lines (`\r?\n[ \t]*\r?\n`) and on single newlines after `:`, `.`, or `?` (`(?<=[:.?])\r?\n`), then inspects the first 4 paragraphs and trailing paragraph (<= 600 chars each; prioritizing the trailing/later paragraphs if paragraph 0 is > 600 chars) to select the actual instruction instead of greeting lines or pasted documents (`easy_doc_with_hard_terms`).
   - Short prompts (`tok < 60`) require `>= 2` distinct hard signals before escalating to `strong`; simple outer wrappers (`grammar`/`spelling`/`proofread`, `translate`, `là gì`/`what does ... mean`) suppress payload escalation *unless* `n_hard >= 2` and `tok >= 60`; overly generic words (`kiến trúc`, `architecture`, `concurrent`, `thẩm định`) are prohibited from regex cues.
   - `tests/test_layout_invariance.py` verifies `original`, `greeting_prefix`, `doc_before_inst`, and `single_newline` variants stay within `0.01` of original score on both `dev` and `val`.
4. **Strong Reference Baselines & Unconstrained Tier Distribution**:
   - `eval.py` compares against both `Filter-Mid Baseline` (outage + fixed SLA filter) and strong **`Structure-Only Baseline` (`r1_cand_c` 7-feature L2-regularized logistic EU, zero keywords, zero `user_tier`)**, reporting paired 95% CIs, cost deltas, and unconstrained tier distribution (requests where all 3 tiers meet SLA and `error_rate <= 0.1`).
5. **Intentional `user_tier` Invariance**:
   - `ctx.user_tier` is intentionally unused because quality (`1.0`) and normalized cost (`-0.3`) carry identical weights across plans; verified by `tests/test_invariants.py`.
6. **Reproducible Evolution History & Live CI Verification**:
   - Every candidate across all 3 blind evolution rounds stores full `dev`/`val` metrics and a relative `diff_from_prev` in `runs/history.json`.
   - CI enforces `sha256sum -c checksums.sha256`, deterministic `data_gen.py`, `render_readme_table.py --check`, `pytest -v`, and live `scripts/verify_history_eval.py` across `dev`, `val`, and `holdout`.

## Scoring Formula

```text
norm_cost = cost_usd(chosen) / cost_usd("strong")
penalty   = (2.0 if latency_ms(chosen) > ctx.sla_max_ms else 0.0)
          + (3.0 if current_error_rate[chosen] > 0.1 else 0.0)
score_i   = 1.0 * quality(chosen) - 0.3 * norm_cost - penalty
```

## Evolution Results (v4 — Seed `20270101`)

<!-- BEGIN:RESULTS_TABLE -->

| Version | Split | Avg Score | Filter-Mid | Gain vs Filter-Mid (95% CI) | Cost vs Filter-Mid | Struct-Only (`r1_cand_c`) | Gain vs Struct-Only (Cost Δ) | Quality Pass | Cost Savings vs Strong | Unconstrained Dist (c/m/s%) | SLA Viol. | Error Viol. | LOC | Latency p95 / 800KB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Token Baseline | `dev` | `0.2856` | `0.5310` | -0.2453 `[-0.3122, -0.1784]` | +22.19% (1.22x) | `0.6128` | -0.3272 `[-0.3973, -0.2571]` (-60.01%) | `50.40%` | `75.94%` | `49.4/44.5/6.1% (n=344)` | `12 (2.40%)` | `20 (4.00%)` | `12` | `0.0003 / 0.0002 ms` |
| Naive Token Baseline | `val` | `0.1680` | `0.4789` | -0.3109 `[-0.4026, -0.2191]` | +58.52% (1.59x) | `0.5389` | -0.3709 `[-0.4717, -0.2700]` (-50.96%) | `46.33%` | `69.74%` | `46.5/44.5/8.9% (n=202)` | `11 (3.67%)` | `16 (5.33%)` | `12` | `0.0004 / 0.0002 ms` |
| Round 1 (`r1_cand_c`, Structure-Only) | `dev` | `0.6074` | `0.5310` | +0.0764 `[+0.0407, +0.1122]` | +205.36% (3.05x) | `0.6128` | -0.0054 `[-0.0149, +0.0041]` (-0.07%) | `78.80%` | `39.89%` | `0.3/36.6/63.1% (n=344)` | `2 (0.40%)` | `0 (0.00%)` | `65` | `0.0251 / 0.0116 ms` |
| Round 1 (`r1_cand_c`, Structure-Only) | `val` | `0.5447` | `0.4789` | +0.0658 `[+0.0181, +0.1136]` | +220.91% (3.21x) | `0.5389` | +0.0058 `[+0.0001, +0.0115]` (-0.72%) | `73.67%` | `38.75%` | `0.5/38.6/60.9% (n=202)` | `3 (1.00%)` | `0 (0.00%)` | `65` | `0.0139 / 0.0058 ms` |
| Round 2 (kept `r1_cand_c`, Structure-Only) | `dev` | `0.6074` | `0.5310` | +0.0764 `[+0.0407, +0.1122]` | +205.36% (3.05x) | `0.6128` | -0.0054 `[-0.0149, +0.0041]` (-0.07%) | `78.80%` | `39.89%` | `0.3/36.6/63.1% (n=344)` | `2 (0.40%)` | `0 (0.00%)` | `65` | `0.0251 / 0.0116 ms` |
| Round 2 (kept `r1_cand_c`, Structure-Only) | `val` | `0.5447` | `0.4789` | +0.0658 `[+0.0181, +0.1136]` | +220.91% (3.21x) | `0.5389` | +0.0058 `[+0.0001, +0.0115]` (-0.72%) | `73.67%` | `38.75%` | `0.5/38.6/60.9% (n=202)` | `3 (1.00%)` | `0 (0.00%)` | `65` | `0.0139 / 0.0058 ms` |
| Round 3 (`r3_cand_c`, Bilingual EU) | `dev` | `0.6303` | `0.5310` | +0.0993 `[+0.0686, +0.1299]` | +124.71% (2.25x) | `0.6128` | +0.0174 `[-0.0090, +0.0438]` (-26.46%) | `75.00%` | `55.76%` | `11.1/59.6/29.4% (n=344)` | `3 (0.60%)` | `0 (0.00%)` | `129` | `0.1427 / 0.3703 ms` |
| Round 3 (`r3_cand_c`, Bilingual EU) | `val` | `0.5552` | `0.4789` | +0.0763 `[+0.0334, +0.1192]` | +148.19% (2.48x) | `0.5389` | +0.0163 `[-0.0240, +0.0566]` (-23.22%) | `69.67%` | `52.63%` | `8.9/57.9/33.2% (n=202)` | `4 (1.33%)` | `0 (0.00%)` | `129` | `0.1641 / 0.3867 ms` |
| **Audited Final (`r3_cand_c_layout_hardened`)** | `dev` | `0.6303` | `0.5310` | +0.0993 `[+0.0686, +0.1299]` | +124.71% (2.25x) | `0.6128` | +0.0174 `[-0.0090, +0.0438]` (-26.46%) | `75.00%` | `55.76%` | `11.1/59.6/29.4% (n=344)` | `3 (0.60%)` | `0 (0.00%)` | `146` | `0.2267 / 0.1027 ms` |
| **Audited Final (`r3_cand_c_layout_hardened`)** | `val` | `0.5552` | `0.4789` | +0.0763 `[+0.0334, +0.1192]` | +148.19% (2.48x) | `0.5389` | +0.0163 `[-0.0240, +0.0566]` (-23.22%) | `69.67%` | `52.63%` | `8.9/57.9/33.2% (n=202)` | `4 (1.33%)` | `0 (0.00%)` | `146` | `0.2769 / 0.1250 ms` |
| **Blind Holdout (run #2 on same v4 split)** | `holdout` | `0.6322` | `0.5410` | +0.0912 `[+0.0412, +0.1412]` | +115.01% (2.15x) | `0.5846` | +0.0477 `[+0.0054, +0.0899]` (-31.63%) | `74.50%` | `58.04%` | `10.8/65.9/23.3% (n=129)` | `1 (0.50%)` | `0 (0.00%)` | `146` | `0.3187 / 0.1298 ms` |

### Holdout Baseline Decomposition (`data/holdout.jsonl`, run #2 on same v4 split)

| Router / Baseline | Avg Score | Final Router Gain Over Row (95% CI) | Final Router Cost Δ Over Row | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `Filter-Mid Baseline` | `0.5410` | `+0.0912` `[+0.0412, +0.1412]` | `+115.01% (2.15x)` | Outage (`<=0.1`) + fixed SLA filter |
| `Structure-Only Baseline` (`r1_cand_c`) | `0.5846` | `+0.0477` `[+0.0054, +0.0899]` | `-31.63%` | Metadata-only EU (no keywords, no `user_tier`) |
| **Final `router.py` (`146` LOC)** | **`0.6322`** | — | — | `pass=74.50%`, `tier=21.5/57.5/21.0%`, `unconstrained=10.8/65.9/23.3%` (`n=129/200`), `err=0`, `sla=1` |

### Key Takeaway (auto-generated from `runs/history.json`)

- **vs `Filter-Mid Baseline`**: `dev` `+0.0993` (`[+0.0686, +0.1299]`, cost `+124.71%`), `val` `+0.0763` (`[+0.0334, +0.1192]`, cost `+148.19%`), `holdout` **`+0.0912`** (`[+0.0412, +0.1412]`, cost `+115.01%`).
- **vs strong `Structure-Only Baseline` (`r1_cand_c` in `eval.py`)**: `dev` `+0.0174` (`[-0.0090, +0.0438]`, cost `-26.46%`), `val` `+0.0163` (`[-0.0240, +0.0566]`, cost `-23.22%`), `holdout` **`+0.0477`** (`[+0.0054, +0.0899]`, cost **`-31.63%`**).
- **vs v4 Round 1 keyword-free winner (`r1_cand_c`, fitted on v4 `dev`)**: `dev` `+0.0229` (`0.6074 -> 0.6303`), `val` `+0.0105` (`0.5447 -> 0.5552`).
- **Unconstrained routing share (no SLA/outage penalty)**: `cheap/mid/strong` = `11.1/59.6/29.4%` (`dev`, `n=344/500`), `8.9/57.9/33.2%` (`val`, `n=202/300`), `10.8/65.9/23.3%` (`holdout`, `n=129/200`).
- **Holdout re-run transparency**: run #1 (commit `b8c1fcd`, `129` LOC) scored `0.6322`; run #2 (same v4 `seed=20270101` split, `146` LOC, post-Round-4 layout fix) scored `0.6322`.

*Generated automatically by `python scripts/render_readme_table.py --write` from `runs/history.json`; verified in CI via `--check` and `scripts/verify_history_eval.py`.*
<!-- END:RESULTS_TABLE -->

## Quickstart

```bash
# Verify frozen Phase 1 SHA-256 checksums
sha256sum -c checksums.sha256

# Regenerate synthetic dataset (1,000 records, deterministic seed=20270101)
python3 data_gen.py

# Verify README tables & candidate diffs match runs/history.json
python3 scripts/render_readme_table.py --check

# Verify live eval.py outputs match runs/history.json
python3 scripts/verify_history_eval.py --splits dev,val,holdout

# Run full contract, sandbox isolation, timeout, invariant & README sync suite
pytest -v
```

## Platform Support

- `eval.py` runs on **Linux and macOS (POSIX)** only, because its subprocess sandbox depends on Python's POSIX `resource` (`RLIMIT_NOFILE` / `RLIMIT_NPROC`) and `select` modules on pipe file descriptors.
- On Windows, run the evaluator and test suite inside **WSL2** or a Linux container. (`router.py` itself is pure portable Python stdlib.)
