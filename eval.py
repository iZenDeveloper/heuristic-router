"""Independent evaluator and AST contract guard for heuristic-router.

CLI:
    python eval.py --split dev|val|holdout --router router.py [--data-dir data] [--json]

Guarantees:
  - Rejects non-stdlib imports, OS/IO/network/nondeterminism modules, forbidden
    builtins, dunder escapes, >150 physical lines, crashes, invalid tiers, or
    mean latency >= 2.0 ms with SCORE: -9999.0 and exit code 1.
  - On --split val and --split holdout, prints ONLY aggregate metrics (never any
    per-request error details, IDs, or prompts).
"""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from schema import TIERS, RequestContext, Tier

MAX_LOC = 150
MAX_AVG_LATENCY_MS = 2.0
ERROR_RATE_THRESHOLD = 0.1
TIER_RANK: dict[Tier, int] = {"cheap": 0, "mid": 1, "strong": 2}

FORBIDDEN_STDLIB: frozenset[str] = frozenset(
    {
        "os",
        "posix",
        "nt",
        "pathlib",
        "shutil",
        "glob",
        "fnmatch",
        "tempfile",
        "io",
        "fileinput",
        "stat",
        "linecache",
        "mmap",
        "fcntl",
        "resource",
        "subprocess",
        "multiprocessing",
        "threading",
        "concurrent",
        "asyncio",
        "signal",
        "pty",
        "tty",
        "termios",
        "syslog",
        "pwd",
        "grp",
        "ctypes",
        "sys",
        "builtins",
        "importlib",
        "pkgutil",
        "runpy",
        "code",
        "codeop",
        "inspect",
        "gc",
        "traceback",
        "faulthandler",
        "venv",
        "ensurepip",
        "socket",
        "ssl",
        "http",
        "urllib",
        "ftplib",
        "poplib",
        "imaplib",
        "smtplib",
        "telnetlib",
        "xmlrpc",
        "socketserver",
        "webbrowser",
        "wsgiref",
        "select",
        "selectors",
        "ipaddress",
        "sqlite3",
        "dbm",
        "shelve",
        "pickle",
        "marshal",
        "gzip",
        "bz2",
        "lzma",
        "zipfile",
        "tarfile",
        "csv",
        "configparser",
        "logging",
        "random",
        "secrets",
        "time",
        "datetime",
        "uuid",
        "pdb",
        "bdb",
        "profile",
        "cProfile",
        "timeit",
        "trace",
        "unittest",
    }
)

FORBIDDEN_BUILTINS: frozenset[str] = frozenset(
    {
        "open",
        "eval",
        "exec",
        "compile",
        "__import__",
        "input",
        "breakpoint",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "dir",
        "__builtins__",
        "memoryview",
    }
)

ALLOWED_IMPORTS: frozenset[str] = (
    (sys.stdlib_module_names - FORBIDDEN_STDLIB) | {"schema"}
)


def validate_router_ast(router_path: Path) -> list[str]:
    """Statically validate router.py against LOC, import, IO, and signature rules."""
    violations: list[str] = []
    if not router_path.exists():
        return [f"Router file not found: {router_path}"]

    source = router_path.read_text(encoding="utf-8")
    lines = source.splitlines()
    if len(lines) > MAX_LOC:
        violations.append(f"Line count {len(lines)} exceeds limit of {MAX_LOC}")

    try:
        tree = ast.parse(source, filename=str(router_path))
    except SyntaxError as exc:
        return [f"SyntaxError at line {exc.lineno}: {exc.msg}"]

    route_func: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "route":
            route_func = node
            break

    if route_func is None:
        violations.append("Missing top-level function: def route(ctx: RequestContext) -> Tier")
    else:
        pos_args = route_func.args.posonlyargs + route_func.args.args
        n_required = len(pos_args) - len(route_func.args.defaults)
        if len(pos_args) < 1 or n_required > 1:
            violations.append("route() must accept exactly 1 positional argument (ctx)")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top_pkg = alias.name.split(".")[0]
                if top_pkg not in ALLOWED_IMPORTS:
                    violations.append(f"Forbidden import '{alias.name}' at line {node.lineno}")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                violations.append(f"Relative import forbidden at line {node.lineno}")
            else:
                mod = node.module or ""
                top_pkg = mod.split(".")[0]
                if top_pkg not in ALLOWED_IMPORTS:
                    violations.append(f"Forbidden import from '{mod}' at line {node.lineno}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_BUILTINS:
                violations.append(f"Forbidden identifier '{node.id}' at line {node.lineno}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_BUILTINS:
                violations.append(f"Forbidden call '{node.func.id}()' at line {node.lineno}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                violations.append(f"Forbidden dunder attribute '{node.attr}' at line {node.lineno}")

    return violations


def load_route_fn(router_path: Path) -> Callable[[RequestContext], Tier]:
    """Dynamically load route() from a validated router file."""
    spec = importlib.util.spec_from_file_location("candidate_router", router_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {router_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fn = getattr(module, "route", None)
    if not callable(fn):
        raise RuntimeError("Loaded module does not expose callable route()")
    return fn


def score_request(
    ctx: RequestContext,
    ground_truth: dict[str, dict[str, float]],
    chosen: Tier,
) -> dict[str, Any]:
    """Compute exact per-request score and diagnostic flags."""
    gt_c = ground_truth[chosen]
    strong_cost = float(ground_truth["strong"]["cost_usd"])
    chosen_cost = float(gt_c["cost_usd"])
    norm_cost = chosen_cost / strong_cost if strong_cost > 0 else 0.0

    sla_violated = float(gt_c["latency_ms"]) > ctx.sla_max_ms
    err_violated = float(ctx.current_error_rate[chosen]) > ERROR_RATE_THRESHOLD
    penalty = (2.0 if sla_violated else 0.0) + (3.0 if err_violated else 0.0)
    quality = float(gt_c["quality"])
    score = 1.0 * quality - 0.3 * norm_cost - penalty

    return {
        "score": score,
        "quality": quality,
        "cost_usd": chosen_cost,
        "strong_cost_usd": strong_cost,
        "norm_cost": norm_cost,
        "latency_ms": float(gt_c["latency_ms"]),
        "sla_violated": sla_violated,
        "err_violated": err_violated,
        "penalty": penalty,
    }


def _best_tier_for_record(
    ctx: RequestContext,
    ground_truth: dict[str, dict[str, float]],
) -> tuple[Tier, dict[str, Any]]:
    best_tier: Tier = "cheap"
    best_info = score_request(ctx, ground_truth, "cheap")
    for tier in TIERS[1:]:
        info = score_request(ctx, ground_truth, tier)
        if info["score"] > best_info["score"]:
            best_tier = tier
            best_info = info
    return best_tier, best_info


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def evaluate(
    split: str,
    router_path: Path,
    data_dir: Path,
) -> tuple[int, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run AST checks and evaluate router on requested split."""
    violations = validate_router_ast(router_path)
    if violations:
        return 1, {"error": "AST/Contract violation", "violations": violations, "avg_score": -9999.0}, [], []

    loc = len(router_path.read_text(encoding="utf-8").splitlines())
    dataset_path = data_dir / f"{split}.jsonl"
    if not dataset_path.exists():
        return 1, {"error": f"Dataset not found: {dataset_path}", "avg_score": -9999.0}, [], []

    try:
        route_fn = load_route_fn(router_path)
    except Exception as exc:  # noqa: BLE001
        return 1, {"error": f"Router import error: {exc}", "avg_score": -9999.0}, [], []

    records: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        return 1, {"error": f"Empty dataset: {dataset_path}", "avg_score": -9999.0}, [], []

    latencies_ms: list[float] = []
    tier_counts: dict[str, int] = {t: 0 for t in TIERS}
    total_score = 0.0
    total_quality = 0.0
    total_cost = 0.0
    total_strong_cost = 0.0
    sla_violations = 0
    err_violations = 0
    under_cases: list[dict[str, Any]] = []
    over_cases: list[dict[str, Any]] = []

    for rec in records:
        ctx = RequestContext.from_dict(rec["context"])
        gt = rec["ground_truth"]
        t0 = time.perf_counter()
        try:
            chosen = route_fn(ctx)
        except Exception as exc:  # noqa: BLE001
            return 1, {"error": f"Runtime exception in route(): {exc}", "avg_score": -9999.0}, [], []
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        if chosen not in TIERS:
            return 1, {"error": f"Invalid tier returned: {chosen!r}", "avg_score": -9999.0}, [], []

        info = score_request(ctx, gt, chosen)
        tier_counts[chosen] += 1
        total_score += info["score"]
        total_quality += info["quality"]
        total_cost += info["cost_usd"]
        total_strong_cost += info["strong_cost_usd"]
        if info["sla_violated"]:
            sla_violations += 1
        if info["err_violated"]:
            err_violations += 1

        if split == "dev":
            best_tier, best_info = _best_tier_for_record(ctx, gt)
            regret = best_info["score"] - info["score"]
            if regret > 1e-9:
                snippet = " ".join(ctx.prompt_text.split())[:220]
                detail = {
                    "id": rec["id"],
                    "chosen": chosen,
                    "best": best_tier,
                    "chosen_score": round(info["score"], 4),
                    "best_score": round(best_info["score"], 4),
                    "regret": round(regret, 4),
                    "chosen_quality": info["quality"],
                    "best_quality": best_info["quality"],
                    "chosen_lat_ms": int(info["latency_ms"]),
                    "sla_max_ms": ctx.sla_max_ms,
                    "sla_violated": info["sla_violated"],
                    "chosen_err_rate": ctx.current_error_rate[chosen],
                    "err_violated": info["err_violated"],
                    "prompt_tokens": ctx.prompt_tokens,
                    "history_turns": ctx.history_turns,
                    "has_code_or_json": ctx.has_code_or_json,
                    "user_tier": ctx.user_tier,
                    "error_rates": ctx.current_error_rate,
                    "prompt_snippet": snippet,
                }
                if TIER_RANK[chosen] < TIER_RANK[best_tier]:
                    under_cases.append(detail)
                elif TIER_RANK[chosen] > TIER_RANK[best_tier]:
                    over_cases.append(detail)

    n = len(records)
    avg_latency_ms = sum(latencies_ms) / n
    p95_latency_ms = _percentile(latencies_ms, 95.0)
    if avg_latency_ms >= MAX_AVG_LATENCY_MS:
        return (
            1,
            {
                "error": f"Average latency {avg_latency_ms:.4f} ms >= {MAX_AVG_LATENCY_MS} ms limit",
                "avg_score": -9999.0,
                "avg_latency_ms": round(avg_latency_ms, 4),
                "p95_latency_ms": round(p95_latency_ms, 4),
            },
            [],
            [],
        )

    cost_savings_pct = (
        (1.0 - (total_cost / total_strong_cost)) * 100.0 if total_strong_cost > 0 else 0.0
    )
    summary: dict[str, Any] = {
        "split": split,
        "router": str(router_path),
        "n_records": n,
        "loc": loc,
        "avg_score": round(total_score / n, 6),
        "quality_pass_rate": round(total_quality / n, 6),
        "cost_savings_pct": round(cost_savings_pct, 2),
        "tier_dist": {t: round(tier_counts[t] / n * 100.0, 2) for t in TIERS},
        "tier_counts": tier_counts,
        "sla_violation_rate": round(sla_violations / n, 6),
        "sla_violations": sla_violations,
        "err_violation_rate": round(err_violations / n, 6),
        "err_violations": err_violations,
        "avg_latency_ms": round(avg_latency_ms, 5),
        "p95_latency_ms": round(p95_latency_ms, 5),
    }

    under_cases.sort(key=lambda d: d["regret"], reverse=True)
    over_cases.sort(key=lambda d: d["regret"], reverse=True)
    return 0, summary, under_cases[:5], over_cases[:5]


def _print_case_block(title: str, cases: list[dict[str, Any]]) -> None:
    print(f"\n--- {title} (top {len(cases)}) ---")
    if not cases:
        print("  (none)")
        return
    for rank, c in enumerate(cases, start=1):
        print(
            f"  #{rank} [{c['id']}] chosen={c['chosen']} -> best={c['best']} | "
            f"score={c['chosen_score']:.3f} vs {c['best_score']:.3f} (regret={c['regret']:.3f})"
        )
        print(
            f"     q={c['chosen_quality']:.0f}->{c['best_quality']:.0f} | "
            f"lat={c['chosen_lat_ms']}ms / sla={c['sla_max_ms']}ms (viol={c['sla_violated']}) | "
            f"err={c['chosen_err_rate']:.3f} (viol={c['err_violated']})"
        )
        print(
            f"     tok={c['prompt_tokens']} turns={c['history_turns']} "
            f"code/json={c['has_code_or_json']} user={c['user_tier']} errs={c['error_rates']}"
        )
        print(f"     prompt: {c['prompt_snippet']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a heuristic API router.")
    parser.add_argument("--split", choices=("dev", "val", "holdout"), required=True)
    parser.add_argument("--router", default="router.py")
    parser.add_argument("--data-dir", default=str(ROOT / "data"))
    parser.add_argument("--json", action="store_true", help="Output aggregate metrics as JSON")
    args = parser.parse_args()

    router_path = Path(args.router)
    if not router_path.is_absolute():
        router_path = (Path.cwd() / router_path).resolve()
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = (Path.cwd() / data_dir).resolve()

    code, summary, under_top5, over_top5 = evaluate(args.split, router_path, data_dir)

    if code != 0:
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(f"EVAL FAILED: {summary.get('error')}")
            for v in summary.get("violations", []):
                print(f"  - {v}")
            print("SCORE: -9999.0")
        sys.exit(code)

    if args.json:
        # Never leak individual cases on val/holdout (or even in JSON mode unless dev needed).
        print(json.dumps(summary, indent=2))
        sys.exit(0)

    print(f"=== Evaluation Report: split={summary['split']} | router={Path(summary['router']).name} ===")
    print(f"  Records           : {summary['n_records']}")
    print(f"  Router LOC        : {summary['loc']} / {MAX_LOC}")
    print(f"  Avg Score         : {summary['avg_score']:.4f}")
    print(f"  Quality Pass Rate : {summary['quality_pass_rate'] * 100:.2f}%")
    print(f"  Cost Savings      : {summary['cost_savings_pct']:.2f}% vs always-strong")
    print(
        f"  Tier Distribution : cheap={summary['tier_dist']['cheap']:.1f}% "
        f"| mid={summary['tier_dist']['mid']:.1f}% | strong={summary['tier_dist']['strong']:.1f}%"
    )
    print(
        f"  SLA Violations    : {summary['sla_violations']}/{summary['n_records']} "
        f"({summary['sla_violation_rate'] * 100:.2f}%)"
    )
    print(
        f"  Error Violations  : {summary['err_violations']}/{summary['n_records']} "
        f"({summary['err_violation_rate'] * 100:.2f}%)"
    )
    print(
        f"  Route Latency     : avg={summary['avg_latency_ms']:.4f} ms | "
        f"p95={summary['p95_latency_ms']:.4f} ms (limit < {MAX_AVG_LATENCY_MS:.1f} ms)"
    )

    if args.split == "dev":
        _print_case_block("Top 5 Under-routing", under_top5)
        _print_case_block("Top 5 Over-routing", over_top5)


if __name__ == "__main__":
    main()
