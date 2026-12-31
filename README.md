# heuristic-router (v3 — Subprocess Sandbox & Blind Holdout)

A self-contained Python benchmark demonstrating **Heuristic Learning** for a **Multi-Model API Router** (`cheap` | `mid` | `strong`): evolving pure, deterministic Python heuristics (zero neural networks, zero LLM calls at inference) against a subprocess-isolated evaluator and noisy synthetic benchmark.

## Directory Layout

```text
heuristic-router/
├── schema.py                # Frozen RequestContext dataclass (MappingProxyType error rates)
├── router.py                # Target routing function (the ONLY code file evolved in Phase 2)
├── data_gen.py              # Deterministic synthetic benchmark generator (seed=20261231)
├── eval.py                  # Subprocess-isolated evaluator + Filter-Mid & Structure-Only baselines
├── scripts/
│   └── render_readme_table.py # Auto-generates & verifies README tables from runs/history.json
├── checksums.sha256         # Phase 1 SHA-256 lockfile verified in CI
├── pyproject.toml           # Python >= 3.10 metadata (zero runtime dependencies)
├── .github/workflows/ci.yml # GitHub Actions CI (Python 3.10 / 3.11 / 3.12)
├── tests/
│   ├── test_contract.py     # Contract, AST/sandbox exploits, OS isolation, ack/wrapper & O(1) tests
│   ├── test_invariants.py   # Intentional user_tier invariance tests
│   └── test_readme_sync.py  # Verifies README tables match runs/history.json
├── data/
│   ├── dev.jsonl            # 500 records (full Top-5 error diagnostics allowed)
│   ├── val.jsonl            # 300 records (aggregate metrics only)
│   └── holdout.jsonl        # 200 records (fresh unseen domains, physically isolated in Phase 2)
└── runs/
    └── history.json         # Full score progression, dev-val gaps, diffs & blind holdout result
```

## Security & Robustness Architecture (Addressing Round 2 Review)

1. **OS-Level Subprocess Sandbox (`eval.py`, `[BLOCKER 2]`)**:
   - **Primary boundary**: `router.py` runs inside a dedicated `python -I` child process in an empty temporary cwd with `resource.setrlimit(RLIMIT_NOFILE, (0, 0))` (and best-effort `RLIMIT_NPROC=(0, 0)`) applied *before* compiling or executing router code. The worker only receives `RequestContext` dicts over stdin/stdout pipes and never sees `ground_truth`, `eval.py`, or any `data/` path.
   - **Defense-in-depth AST & runtime guard**: Removes `operator` and `string` from the strict import allowlist, bans `gi_frame`/`cr_frame`/`ag_frame`/`tb_frame`/`f_back`/`f_globals`/`f_locals`/`f_builtins`/`from_dict`, forbids **all** attribute assignments/deletions (`ast.Store` / `ast.Del`), wraps `current_error_rate` in `types.MappingProxyType`, and retains an immutable reference to `RequestContext.from_dict` inside the worker.
2. **Safe Pure-Ack Guard & Short High-Turn Real Tasks (`router.py` & `data_gen.py`, `[BLOCKER 1]`)**:
   - Eliminates the broken `(turns >= 7 and tok < 65)` auto-ack shortcut. Messages only qualify as `is_ack` when matching gratitude/confirmation with `not has_code_or_json`, short token/word count, no `"?"`, zero hard/medium cues, and zero general task/imperative verbs.
   - Benchmark v3 (`seed=20261231`) adds `medium_high_turn_short` and `hard_high_turn_short` archetypes so high-turn terse requests are actively tested alongside pure acknowledgements.
3. **Simple-Wrapper Suppression & Disjoint Holdout (`router.py`, `[MAJOR 4]`)**:
   - Grammar/spelling/proofread, translation, and plain-language definition prefixes suppress hard-term escalation inside quoted payloads and avoid ambiguous bare `"proof"` triggers.
   - `data_gen.py` uses brand-new unseen holdout domains (geothermal dispatch, railway interlocking, actuarial treaties, clinical trials, crane telemetry, hydrology). Phase 2 ran inside a fresh-context isolated subagent while `data_gen.py` and `data/holdout.jsonl` were physically removed from the workspace.
   - Post-audit decontamination stripped review-specific test phrases from `_HARD_RE` before locking final `router.py` (all 16 tests still pass).
4. **Two Reference Baselines + Cost Deltas (`eval.py`, `[MAJOR 5]`)**:
   - Compares every router against both `Filter-Mid Baseline` (outage + fixed SLA filter) and `Structure-Only Baseline` (metadata-only expected utility, zero keywords, zero `user_tier`), reporting paired 95% confidence intervals and signed cost deltas.
5. **Intentional `user_tier` Invariance (`router.py`, `[MINOR 6]`)**:
   - `ctx.user_tier` is intentionally unused because the objective weights quality (`1.0`) and normalized cost (`-0.3`) identically for `free` and `paid`; omitting it avoids plan-tier shortcut overfitting and is verified by `tests/test_invariants.py`.
6. **Auto-Generated Tables Verified in CI (`scripts/render_readme_table.py`, `[BLOCKER 3]`)**:
   - All results tables below are generated directly from `runs/history.json` and checked on every push/PR in GitHub Actions and `pytest`.

## Scoring Formula

```text
norm_cost = cost_usd(chosen) / cost_usd("strong")
penalty   = (2.0 if latency_ms(chosen) > ctx.sla_max_ms else 0.0)
          + (3.0 if current_error_rate[chosen] > 0.1 else 0.0)
score_i   = 1.0 * quality(chosen) - 0.3 * norm_cost - penalty
```

## Evolution Results (v3 — Seed `20261231`)

<!-- BEGIN:RESULTS_TABLE -->

| Version | Split | Avg Score | Filter-Mid | Gain vs Filter-Mid (95% CI) | Cost vs Filter-Mid | Struct-Only | Gain vs Struct-Only (95% CI) | Quality Pass | Cost Savings vs Strong | SLA Viol. | Error Viol. | LOC | Latency p95 / 800KB |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Token Baseline | `dev` | `0.2146` | `0.4971` | -0.2825 `[-0.3561, -0.2089]` | +14.82% (1.15x) | `0.5698` | -0.3552 `[-0.4319, -0.2785]` | `51.20%` | `77.43%` | `16 (3.20%)` | `31 (6.20%)` | `12` | `0.0004 / 0.0002 ms` |
| Naive Token Baseline | `val` | `0.1974` | `0.5276` | -0.3302 `[-0.4284, -0.2320]` | +28.27% (1.28x) | `0.5538` | -0.3564 `[-0.4580, -0.2548]` | `51.33%` | `73.47%` | `9 (3.00%)` | `20 (6.67%)` | `12` | `0.0004 / 0.0002 ms` |
| Round 1 (`r1_cand_c`, Structure-Only) | `dev` | `0.5931` | `0.4971` | +0.0961 `[+0.0612, +0.1310]` | +218.06% (3.18x) | `0.5698` | +0.0234 `[+0.0024, +0.0443]` | `77.00%` | `37.47%` | `1 (0.20%)` | `0 (0.00%)` | `61` | `0.0165 / 0.0047 ms` |
| Round 1 (`r1_cand_c`, Structure-Only) | `val` | `0.5980` | `0.5276` | +0.0704 `[+0.0291, +0.1116]` | +193.68% (2.94x) | `0.5538` | +0.0442 `[+0.0170, +0.0713]` | `78.67%` | `39.25%` | `2 (0.67%)` | `0 (0.00%)` | `61` | `0.0198 / 0.0056 ms` |
| Round 2 (`r2_cand_c`, Bilingual EU) | `dev` | `0.6079` | `0.4971` | +0.1109 `[+0.0765, +0.1452]` | +147.98% (2.48x) | `0.5698` | +0.0382 `[+0.0105, +0.0658]` | `74.20%` | `51.25%` | `3 (0.60%)` | `0 (0.00%)` | `138` | `0.4500 / 0.5040 ms` |
| Round 2 (`r2_cand_c`, Bilingual EU) | `val` | `0.6016` | `0.5276` | +0.0740 `[+0.0340, +0.1140]` | +130.51% (2.31x) | `0.5538` | +0.0478 `[+0.0127, +0.0830]` | `74.67%` | `52.32%` | `3 (1.00%)` | `0 (0.00%)` | `138` | `0.4254 / 0.4465 ms` |
| Round 3 (`r3_cand_c`, Bilingual EU) | `dev` | `0.6177` | `0.4971` | +0.1206 `[+0.0886, +0.1526]` | +152.97% (2.53x) | `0.5698` | +0.0479 `[+0.0227, +0.0732]` | `74.60%` | `50.27%` | `1 (0.20%)` | `0 (0.00%)` | `138` | `0.4767 / 0.5308 ms` |
| Round 3 (`r3_cand_c`, Bilingual EU) | `val` | `0.6079` | `0.5276` | +0.0803 `[+0.0398, +0.1207]` | +132.25% (2.32x) | `0.5538` | +0.0541 `[+0.0217, +0.0865]` | `74.67%` | `51.96%` | `2 (0.67%)` | `0 (0.00%)` | `138` | `0.3724 / 0.4292 ms` |
| **Audited Final (`r3_cand_c_decontaminated`)** | `dev` | `0.6176` | `0.4971` | +0.1205 `[+0.0885, +0.1525]` | +153.15% (2.53x) | `0.5698` | +0.0478 `[+0.0226, +0.0731]` | `74.60%` | `50.24%` | `1 (0.20%)` | `0 (0.00%)` | `135` | `0.3830 / 0.3948 ms` |
| **Audited Final (`r3_cand_c_decontaminated`)** | `val` | `0.6077` | `0.5276` | +0.0801 `[+0.0396, +0.1205]` | +132.50% (2.33x) | `0.5538` | +0.0539 `[+0.0215, +0.0863]` | `74.67%` | `51.91%` | `2 (0.67%)` | `0 (0.00%)` | `135` | `0.3719 / 0.4024 ms` |
| **Blind Holdout (single final run)** | `holdout` | `0.5464` | `0.4812` | +0.0652 `[+0.0124, +0.1180]` | +187.09% (2.87x) | `0.5282` | +0.0183 `[-0.0092, +0.0458]` | `70.00%` | `48.63%` | `1 (0.50%)` | `0 (0.00%)` | `143` | `0.4108 / 0.3883 ms` |

### Blind Holdout Baseline Decomposition (`data/holdout.jsonl`, single run)

| Router / Baseline | Avg Score | Final Router Gain Over Row (95% CI) | Final Router Cost Δ Over Row | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `Filter-Mid Baseline` | `0.4812` | `+0.0652` `[+0.0124, +0.1180]` | `+187.09% (2.87x)` | Outage (`<=0.1`) + fixed SLA filter |
| `Structure-Only Baseline` | `0.5282` | `+0.0183` `[-0.0092, +0.0458]` | `+2.95%` | Metadata-only EU (no keywords, no `user_tier`) |
| **Final `router.py` (`143` LOC)** | **`0.5464`** | — | — | `pass=70.00%`, `tier=26.0% / 34.5% / 39.5%`, `err=0`, `sla=1` |

*Generated automatically by `python scripts/render_readme_table.py --write` from `runs/history.json`; verified in CI via `--check`.*
<!-- END:RESULTS_TABLE -->

## Quickstart

```bash
# Verify frozen Phase 1 SHA-256 checksums
sha256sum -c checksums.sha256

# Regenerate synthetic dataset (1,000 records, deterministic seed=20261231)
python3 data_gen.py

# Verify README results tables match runs/history.json
python3 scripts/render_readme_table.py --check

# Run full contract, sandbox isolation, invariant & README sync suite
pytest -v

# Evaluate router on any split
python3 eval.py --split dev --router router.py
python3 eval.py --split val --router router.py
python3 eval.py --split holdout --router router.py
```

## Key Takeaway for Production

- On `dev` and `val` (in-domain phrasing), adding compound-safe bilingual cues on top of `Structure-Only` adds **`+0.0478` to `+0.0539`** score (95% CI strictly positive) while cutting cost **`-6.56%` to `-10.79%`** vs `Structure-Only`.
- On the 200-record **completely unseen-domain blind holdout**, the router clearly beats `Filter-Mid` (`+0.0652`, 95% CI `[+0.0124, +0.1180]`), while the marginal gain over keyword-free `Structure-Only` narrows to **`+0.0183`** (95% CI `[-0.0092, +0.0458]`). That reinforces the right production path: keep outage/SLA filtering + structural utility + `O(1)` windowing, and replace synthetic data with real shadow-evaluated gateway logs before trusting lexical heuristics in live traffic.
