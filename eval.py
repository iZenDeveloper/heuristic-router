"""Independent evaluator and subprocess-isolated sandbox for heuristic-router.

CLI:
    python eval.py --split dev|val|holdout --router router.py [--data-dir data] [--json]

Isolation architecture:
  - Primary boundary (OS process isolation): router.py executes ONLY inside a
    dedicated `python -I` worker subprocess running in an empty temp cwd with
    RLIMIT_NOFILE=(0, 0) (and best-effort RLIMIT_NPROC=(0, 0)) locked BEFORE
    compiling or executing router source. The child process only receives
    RequestContext payloads over stdin/stdout pipes and NEVER sees ground_truth,
    eval.py, or any data/ path.
  - Secondary defense-in-depth: strict AST allowlist (blocking operator/string,
    frame/generator introspection attrs, all attribute stores/deletes, private
    attrs, and format escapes) plus restricted runtime __builtins__.
  - Enforces <=150 physical lines, mean split latency < 2.0 ms, AND worst-case
    large-prompt latency (50KB & 800KB) < 2.0 ms.
  - On --split val and --split holdout, prints ONLY aggregate metrics.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import select
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from schema import TIERS, RequestContext, Tier

MAX_LOC = 150
MAX_AVG_LATENCY_MS = 2.0
MAX_STRESS_LATENCY_MS = 2.0
MAX_STRESS_WALL_PER_CALL_MS = 10.0
SANDBOX_TIMEOUT_S = 15.0
ERROR_RATE_THRESHOLD = 0.1
TIER_RANK: dict[Tier, int] = {"cheap": 0, "mid": 1, "strong": 2}

# Strict allowlist of pure-computation imports (operator & string removed).
ALLOWED_BARE_IMPORTS: frozenset[str] = frozenset(
    {
        "schema",
        "math",
        "re",
        "unicodedata",
        "itertools",
        "bisect",
        "heapq",
    }
)

ALLOWED_FROM_IMPORTS: dict[str, frozenset[str] | None] = {
    "__future__": frozenset({"annotations"}),
    "schema": frozenset({"RequestContext", "Tier", "TIERS"}),
    "math": None,
    "re": frozenset(
        {
            "compile",
            "search",
            "match",
            "fullmatch",
            "findall",
            "finditer",
            "sub",
            "split",
            "escape",
            "Pattern",
            "Match",
            "IGNORECASE",
            "MULTILINE",
            "DOTALL",
            "UNICODE",
            "ASCII",
            "VERBOSE",
        }
    ),
    "unicodedata": None,
    "typing": frozenset(
        {
            "Literal",
            "Final",
            "Any",
            "Mapping",
            "Sequence",
            "Callable",
            "NamedTuple",
            "TypedDict",
            "cast",
        }
    ),
    "collections": frozenset({"Counter", "defaultdict", "deque", "namedtuple"}),
    "itertools": None,
    "functools": frozenset({"lru_cache", "cache", "reduce"}),
    "bisect": None,
    "heapq": None,
}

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
        "hasattr",
        "dir",
        "__builtins__",
        "memoryview",
        "type",
        "super",
        "object",
        "format",
        "help",
        "license",
        "credits",
        "copyright",
        "exit",
        "quit",
        "print",
    }
)

FORBIDDEN_ATTRS: frozenset[str] = frozenset(
    {
        "os",
        "sys",
        "io",
        "open",
        "bltns",
        "builtins",
        "enum",
        "copyreg",
        "codecs",
        "abc",
        "posix",
        "nt",
        "system",
        "popen",
        "spawn",
        "fork",
        "eval",
        "exec",
        "compile",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "hasattr",
        "dir",
        "modules",
        "import_module",
        "load_module",
        "exec_module",
        "format",
        "format_map",
        "mro",
        "subclasses",
        "gi_frame",
        "cr_frame",
        "ag_frame",
        "tb_frame",
        "f_back",
        "f_globals",
        "f_locals",
        "f_builtins",
        "f_code",
        "gi_code",
        "cr_code",
        "ag_code",
        "tb_next",
        "attrgetter",
        "itemgetter",
        "methodcaller",
        "Formatter",
        "get_field",
        "vformat",
        "from_dict",
    }
)

SANDBOX_WORKER_CODE = r"""
import bisect
import builtins
import collections
import dataclasses
import functools
import heapq
import itertools
import json
import math
import re
import resource
import sys
import time
import types
import typing
import unicodedata

# Warm lazy codecs/regex caches before locking kernel file-descriptor limit to 0.
unicodedata.normalize("NFC", "Tiếng Việt")
re.compile(r"\btest\b", re.IGNORECASE).findall("test")
"Tiếng Việt".encode("utf-8").decode("utf-8")

ALLOWED_BARE = frozenset({"schema", "math", "re", "unicodedata", "itertools", "bisect", "heapq"})
ALLOWED_FROM = {
    "__future__": frozenset({"annotations"}),
    "schema": frozenset({"RequestContext", "Tier", "TIERS"}),
    "math": None,
    "re": frozenset({
        "compile", "search", "match", "fullmatch", "findall", "finditer", "sub",
        "split", "escape", "Pattern", "Match", "IGNORECASE", "MULTILINE",
        "DOTALL", "UNICODE", "ASCII", "VERBOSE",
    }),
    "unicodedata": None,
    "typing": frozenset({
        "Literal", "Final", "Any", "Mapping", "Sequence", "Callable",
        "NamedTuple", "TypedDict", "cast",
    }),
    "collections": frozenset({"Counter", "defaultdict", "deque", "namedtuple"}),
    "itertools": None,
    "functools": frozenset({"lru_cache", "cache", "reduce"}),
    "bisect": None,
    "heapq": None,
}
SAFE_BUILTIN_NAMES = (
    "abs", "all", "any", "bool", "chr", "dict", "divmod", "enumerate", "filter",
    "float", "frozenset", "hash", "hex", "int", "isinstance", "issubclass", "iter",
    "len", "list", "map", "max", "min", "next", "oct", "ord", "pow", "range",
    "repr", "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple",
    "zip", "Exception", "ValueError", "KeyError", "IndexError", "TypeError",
    "ZeroDivisionError", "RuntimeError",
)
FORBIDDEN_SYMS = frozenset({
    "os", "sys", "io", "open", "bltns", "builtins", "enum", "copyreg", "codecs",
    "abc", "from_dict", "attrgetter", "Formatter", "get_field", "vformat",
})

def _main():
    proto_in = sys.stdin
    proto_out = sys.stdout
    init_line = proto_in.readline()
    if not init_line:
        return
    init = json.loads(init_line)

    # Irreversibly block opening new files/dirs/sockets in this worker process.
    resource.setrlimit(resource.RLIMIT_NOFILE, (0, 0))
    try:
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    except (ValueError, OSError):
        pass

    # Detach standard streams from router scope so stray prints cannot corrupt protocol.
    sys.stdin = None
    sys.stdout = None
    sys.stderr = None

    schema_mod = types.ModuleType("schema")
    sys.modules["schema"] = schema_mod
    builtins.exec(builtins.compile(init["schema_src"], "schema.py", "exec"), schema_mod.__dict__)
    RequestContext = schema_mod.RequestContext
    TIERS = schema_mod.TIERS

    future_mod = types.ModuleType("__future__")
    future_mod.annotations = __future_annotations__
    allowed_mods = {
        "__future__": future_mod,
        "schema": schema_mod,
        "math": math,
        "re": re,
        "unicodedata": unicodedata,
        "typing": typing,
        "collections": collections,
        "itertools": itertools,
        "functools": functools,
        "bisect": bisect,
        "heapq": heapq,
    }

    def guarded_import(name, globals_dict=None, locals_dict=None, fromlist=(), level=0):
        if level != 0:
            raise ImportError("Relative imports forbidden")
        if not fromlist:
            if name not in ALLOWED_BARE or name not in allowed_mods:
                raise ImportError(f"Module '{name}' not allowed")
            return allowed_mods[name]
        if name not in ALLOWED_FROM or name not in allowed_mods:
            raise ImportError(f"Module '{name}' not allowed")
        allowed_syms = ALLOWED_FROM[name]
        for sym in fromlist:
            if sym == "*" or sym.startswith("_") or sym in FORBIDDEN_SYMS:
                raise ImportError(f"Symbol '{sym}' from '{name}' forbidden")
            if allowed_syms is not None and sym not in allowed_syms:
                raise ImportError(f"Symbol '{sym}' not allowed from '{name}'")
        return allowed_mods[name]

    safe_builtins = {k: getattr(builtins, k) for k in SAFE_BUILTIN_NAMES}
    safe_builtins["__import__"] = guarded_import

    # Keep a dedicated immutable reference to from_dict so router monkeypatching cannot affect decoding.
    ctx_cls = RequestContext
    orig_from_dict = RequestContext.from_dict

    def _send(payload):
        proto_out.write(json.dumps(payload) + "\n")
        proto_out.flush()

    def _call_route(fn, ctx):
        t0 = time.perf_counter()
        out = fn(ctx)
        return out, (time.perf_counter() - t0) * 1000.0

    # Expose a minimal schema proxy copy to the router namespace without leaking internals.
    router_ns = {"__name__": "candidate_router", "__builtins__": safe_builtins}
    try:
        code_obj = builtins.compile(init["router_src"], "router.py", "exec")
        builtins.exec(code_obj, router_ns, router_ns)
        route_fn = router_ns.get("route")
        if not callable(route_fn):
            raise RuntimeError("Loaded router does not expose callable route()")
    except Exception as exc:
        _send({"ready": False, "error": f"{type(exc).__name__}: {exc}"})
        return

    _send({"ready": True})

    for line in proto_in:
        if not line.strip():
            continue
        msg = json.loads(line)
        cmd = msg.get("cmd")
        if cmd == "shutdown":
            break
        try:
            if cmd == "route":
                ctx = orig_from_dict.__func__(ctx_cls, msg["context"])
                tier, dt_ms = _call_route(route_fn, ctx)
                if tier not in TIERS:
                    _send({"ok": False, "error": f"Invalid tier returned: {tier!r}"})
                    return
                _send({"ok": True, "tier": tier, "dt_ms": dt_ms})
            elif cmd == "stress":
                n_chars = int(msg["size"])
                block = "Summarize attached operational log:\n" + ("alpha beta 1234 " * (n_chars // 16))
                ctx = ctx_cls(
                    prompt_text=block[:n_chars],
                    prompt_tokens=max(1, n_chars // 4),
                    history_turns=2,
                    has_code_or_json=False,
                    user_tier="paid",
                    sla_max_ms=4000,
                    current_error_rate={"cheap": 0.01, "mid": 0.02, "strong": 0.01},
                )
                route_fn(ctx)
                samples = []
                tiers = []
                for _ in range(5):
                    tier, dt_ms = _call_route(route_fn, ctx)
                    if tier not in TIERS:
                        _send({"ok": False, "error": f"Invalid tier on stress probe: {tier!r}"})
                        return
                    samples.append(dt_ms)
                    tiers.append(tier)
                _send({"ok": True, "avg_ms": sum(samples) / len(samples), "tiers": tiers})
            else:
                _send({"ok": False, "error": f"Unknown cmd: {cmd!r}"})
                return
        except Exception as exc:
            _send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
            return

import __future__ as _future_real
__future_annotations__ = _future_real.annotations
del _future_real
_main()
"""


def _format_router_label(router_path: Path) -> str:
    """Return a portable relative path without leaking host filesystem paths."""
    try:
        return router_path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return router_path.name


def validate_router_ast(router_path: Path) -> list[str]:
    """Statically validate router.py against LOC, strict allowlist, and AST rules."""
    violations: list[str] = []
    if not router_path.exists():
        return [f"Router file not found: {router_path.name}"]

    source = router_path.read_text(encoding="utf-8")
    lines = source.splitlines()
    if len(lines) > MAX_LOC:
        violations.append(f"Line count {len(lines)} exceeds limit of {MAX_LOC}")

    try:
        tree = ast.parse(source, filename=router_path.name)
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
                if alias.name not in ALLOWED_BARE_IMPORTS:
                    violations.append(f"Forbidden import '{alias.name}' at line {node.lineno}")
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                violations.append(f"Relative import forbidden at line {node.lineno}")
                continue
            mod = node.module or ""
            if mod not in ALLOWED_FROM_IMPORTS:
                violations.append(f"Forbidden import from '{mod}' at line {node.lineno}")
                continue
            allowed_syms = ALLOWED_FROM_IMPORTS[mod]
            for alias in node.names:
                sym = alias.name
                if sym == "*":
                    violations.append(f"Wildcard import forbidden at line {node.lineno}")
                elif sym.startswith("_") or sym in FORBIDDEN_ATTRS or sym in FORBIDDEN_BUILTINS:
                    violations.append(f"Forbidden symbol '{sym}' from '{mod}' at line {node.lineno}")
                elif allowed_syms is not None and sym not in allowed_syms:
                    violations.append(
                        f"Symbol '{sym}' not in allowlist for '{mod}' at line {node.lineno}"
                    )
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in FORBIDDEN_BUILTINS:
                violations.append(f"Forbidden identifier '{node.id}' at line {node.lineno}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and (
                node.func.id.startswith("__") or node.func.id in FORBIDDEN_BUILTINS
            ):
                violations.append(f"Forbidden call '{node.func.id}()' at line {node.lineno}")
        elif isinstance(node, ast.Attribute):
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                violations.append(
                    f"Attribute assignment/deletion forbidden at line {node.lineno}"
                )
            elif node.attr.startswith("_"):
                violations.append(
                    f"Forbidden private/dunder attribute '{node.attr}' at line {node.lineno}"
                )
            elif node.attr in FORBIDDEN_ATTRS:
                violations.append(f"Forbidden attribute '{node.attr}' at line {node.lineno}")

    return violations


def run_in_sandbox_worker(
    router_src: str,
    context_dicts: list[dict[str, Any]],
    stress_sizes: tuple[int, ...] = (50_000, 800_000),
    timeout_s: float = SANDBOX_TIMEOUT_S,
) -> tuple[list[Tier], list[float], dict[int, float]]:
    """Run router_src in an isolated child process with RLIMIT_NOFILE=(0,0).

    Uses unbuffered binary pipes and select.select() so a hung router
    (e.g. `while True: pass`) always hits TimeoutError and is killed.
    Never passes ground_truth or filesystem paths to the child process.
    """
    schema_src = (ROOT / "schema.py").read_text(encoding="utf-8")
    empty_cwd = tempfile.mkdtemp(prefix="router_sbx_")
    proc: subprocess.Popen[bytes] | None = None
    deadline = time.monotonic() + timeout_s
    read_buf = bytearray()

    def _send_json_line(payload: dict[str, Any]) -> None:
        assert proc is not None and proc.stdin is not None
        raw = (json.dumps(payload) + "\n").encode("utf-8")
        proc.stdin.write(raw)
        proc.stdin.flush()

    def _read_json_line() -> dict[str, Any]:
        assert proc is not None and proc.stdout is not None
        fd = proc.stdout.fileno()
        while True:
            nl_idx = read_buf.find(b"\n")
            if nl_idx != -1:
                line_bytes = bytes(read_buf[:nl_idx])
                del read_buf[: nl_idx + 1]
                return json.loads(line_bytes.decode("utf-8"))

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Sandbox worker exceeded {timeout_s:.1f}s timeout")

            ready_fds, _, _ = select.select([fd], [], [], remaining)
            if not ready_fds:
                raise TimeoutError(f"Sandbox worker exceeded {timeout_s:.1f}s timeout")

            chunk = os.read(fd, 65536)
            if not chunk:
                err_txt = ""
                if proc.stderr is not None:
                    err_fd = proc.stderr.fileno()
                    err_ready, _, _ = select.select([err_fd], [], [], 0.2)
                    if err_ready:
                        err_txt = os.read(err_fd, 8192).decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"Sandbox worker exited unexpectedly: {err_txt}")
            read_buf.extend(chunk)

    try:
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", SANDBOX_WORKER_CODE],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            cwd=empty_cwd,
            env={"PYTHONUTF8": "1"},
            close_fds=True,
        )
        _send_json_line({"schema_src": schema_src, "router_src": router_src})

        ready = _read_json_line()
        if not ready.get("ready"):
            raise RuntimeError(ready.get("error", "Worker failed to initialize"))

        tiers: list[Tier] = []
        latencies_ms: list[float] = []
        for ctx_dict in context_dicts:
            _send_json_line({"cmd": "route", "context": ctx_dict})
            resp = _read_json_line()
            if not resp.get("ok"):
                raise RuntimeError(resp.get("error", "Worker route() error"))
            tiers.append(resp["tier"])
            latencies_ms.append(float(resp["dt_ms"]))

        stress_ms: dict[int, float] = {}
        for size in stress_sizes:
            t_wall0 = time.perf_counter()
            _send_json_line({"cmd": "stress", "size": size})
            resp = _read_json_line()
            wall_ms_per_call = ((time.perf_counter() - t_wall0) * 1000.0) / 6.0
            if not resp.get("ok"):
                raise RuntimeError(resp.get("error", f"Worker stress({size}) error"))
            child_avg = float(resp["avg_ms"])
            if wall_ms_per_call >= MAX_STRESS_WALL_PER_CALL_MS:
                raise RuntimeError(
                    f"Stress({size}) wall time {wall_ms_per_call:.3f} ms/call exceeded "
                    f"{MAX_STRESS_WALL_PER_CALL_MS:.1f} ms sanity bound"
                )
            stress_ms[size] = child_avg

        try:
            _send_json_line({"cmd": "shutdown"})
        except BrokenPipeError:
            pass
        proc.wait(timeout=3.0)
        return tiers, latencies_ms, stress_ms
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=3.0)
        shutil.rmtree(empty_cwd, ignore_errors=True)


def filter_mid_baseline(ctx: RequestContext) -> Tier:
    """Strong operational reference baseline: always-mid + outage/SLA filter."""
    rates = ctx.current_error_rate
    sla = ctx.sla_max_ms
    min_sla: dict[Tier, int] = {"cheap": 0, "mid": 800, "strong": 2200}

    feasible = [
        t
        for t in TIERS
        if rates.get(t, 0.0) <= ERROR_RATE_THRESHOLD and sla >= min_sla[t]
    ]
    if "mid" in feasible:
        return "mid"
    if "cheap" in feasible:
        return "cheap"
    if "strong" in feasible:
        return "strong"

    healthy = [t for t in TIERS if rates.get(t, 0.0) <= ERROR_RATE_THRESHOLD]
    if healthy:
        return healthy[0]
    return min(TIERS, key=lambda t: (rates.get(t, 1.0), TIER_RANK[t]))


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def structure_only_baseline(ctx: RequestContext) -> Tier:
    """Strong keyword-free reference baseline (r1_cand_c logistic EU).

    Uses only structural metadata (prompt_tokens, history_turns, has_code_or_json),
    SLA, and error rates. Ignores prompt_text and user_tier completely to isolate
    the marginal value of lexical/intent routing over a strong structural router.
    """
    norm_cost: dict[Tier, float] = {"cheap": 0.03125, "mid": 0.21875, "strong": 1.0}
    lat_base: dict[Tier, float] = {"cheap": 198.2, "mid": 553.3, "strong": 1439.5}
    lat_slope: dict[Tier, float] = {"cheap": 0.0407, "mid": 0.0937, "strong": 0.1606}
    lat_sigma: dict[Tier, float] = {"cheap": 0.1593, "mid": 0.1755, "strong": 0.1690}
    weights: dict[Tier, tuple[float, ...]] = {
        "cheap": (-0.166, -1.146, -1.011, -0.153, -0.074, 2.245, 1.740),
        "mid": (1.369, -1.360, -0.533, -0.699, -0.109, 2.213, 1.118),
        "strong": (1.942, 0.041, -0.376, -0.061, -0.150, 0.537, 0.492),
    }
    sqrt2 = math.sqrt(2.0)

    tok = ctx.prompt_tokens
    turns = ctx.history_turns
    code = 1.0 if ctx.has_code_or_json else 0.0
    sla = ctx.sla_max_ms
    rates = ctx.current_error_rate

    feats = (
        1.0,
        math.log1p(tok) / 7.0,
        1.0 if 3 <= turns <= 6 else 0.0,
        1.0 if turns >= 7 else 0.0,
        code,
        1.0 if tok < 180 and turns <= 2 else 0.0,
        1.0 if tok >= 550 and turns <= 2 and code == 0.0 else 0.0,
    )

    best_tier: Tier = "mid"
    best_util = -1e9
    for tier in TIERS:
        w = weights[tier]
        q_hat = _sigmoid(sum(wi * xi for wi, xi in zip(w, feats)))
        if sla <= 0:
            p_breach = 1.0
        else:
            mu = lat_base[tier] + lat_slope[tier] * tok
            sigma = lat_sigma[tier]
            z = (math.log(sla / mu) + 0.5 * sigma * sigma) / (sigma * sqrt2)
            p_breach = 0.5 * math.erfc(z)
        err_pen = 3.0 if rates.get(tier, 1.0) > ERROR_RATE_THRESHOLD else 0.0
        util = q_hat - 0.3 * norm_cost[tier] - 2.0 * p_breach - err_pen
        if util > best_util:
            best_util = util
            best_tier = tier
    return best_tier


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
    timeout_s: float = SANDBOX_TIMEOUT_S,
) -> tuple[int, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run AST checks, execute router in isolated subprocess, and score in parent."""
    violations = validate_router_ast(router_path)
    if violations:
        return (
            1,
            {"error": "AST/Contract violation", "violations": violations, "avg_score": -9999.0},
            [],
            [],
        )

    router_src = router_path.read_text(encoding="utf-8")
    loc = len(router_src.splitlines())
    dataset_path = data_dir / f"{split}.jsonl"
    if not dataset_path.exists():
        return 1, {"error": f"Dataset not found: {split}.jsonl", "avg_score": -9999.0}, [], []

    records: list[dict[str, Any]] = []
    with dataset_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if not records:
        return 1, {"error": f"Empty dataset: {split}.jsonl", "avg_score": -9999.0}, [], []

    context_dicts = [rec["context"] for rec in records]
    try:
        chosen_tiers, latencies_ms, stress_by_size = run_in_sandbox_worker(
            router_src, context_dicts, stress_sizes=(50_000, 800_000), timeout_s=timeout_s
        )
    except Exception as exc:  # noqa: BLE001
        return 1, {"error": f"Sandbox execution failed: {exc}", "avg_score": -9999.0}, [], []

    tier_counts: dict[str, int] = {t: 0 for t in TIERS}
    unconstrained_count = 0
    unconstrained_tier_counts: dict[str, int] = {t: 0 for t in TIERS}
    total_score = 0.0
    total_filter_mid_score = 0.0
    total_filter_mid_cost = 0.0
    diffs_vs_filter_mid: list[float] = []
    total_struct_score = 0.0
    total_struct_cost = 0.0
    diffs_vs_struct: list[float] = []
    total_quality = 0.0
    total_cost = 0.0
    total_strong_cost = 0.0
    sla_violations = 0
    err_violations = 0
    under_cases: list[dict[str, Any]] = []
    over_cases: list[dict[str, Any]] = []

    for rec, chosen in zip(records, chosen_tiers):
        eval_ctx = RequestContext.from_dict(rec["context"])
        gt = rec["ground_truth"]
        info = score_request(eval_ctx, gt, chosen)
        fmid_info = score_request(eval_ctx, gt, filter_mid_baseline(eval_ctx))
        struct_info = score_request(eval_ctx, gt, structure_only_baseline(eval_ctx))

        tier_counts[chosen] += 1
        if all(
            float(eval_ctx.current_error_rate[t]) <= ERROR_RATE_THRESHOLD
            and float(gt[t]["latency_ms"]) <= eval_ctx.sla_max_ms
            for t in TIERS
        ):
            unconstrained_count += 1
            unconstrained_tier_counts[chosen] += 1
        total_score += info["score"]
        total_filter_mid_score += fmid_info["score"]
        total_filter_mid_cost += fmid_info["cost_usd"]
        diffs_vs_filter_mid.append(info["score"] - fmid_info["score"])
        total_struct_score += struct_info["score"]
        total_struct_cost += struct_info["cost_usd"]
        diffs_vs_struct.append(info["score"] - struct_info["score"])
        total_quality += info["quality"]
        total_cost += info["cost_usd"]
        total_strong_cost += info["strong_cost_usd"]
        if info["sla_violated"]:
            sla_violations += 1
        if info["err_violated"]:
            err_violations += 1

        if split == "dev":
            best_tier, best_info = _best_tier_for_record(eval_ctx, gt)
            regret = best_info["score"] - info["score"]
            if regret > 1e-9:
                snippet = " ".join(eval_ctx.prompt_text.split())[:220]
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
                    "sla_max_ms": eval_ctx.sla_max_ms,
                    "sla_violated": info["sla_violated"],
                    "chosen_err_rate": float(eval_ctx.current_error_rate[chosen]),
                    "err_violated": info["err_violated"],
                    "prompt_tokens": eval_ctx.prompt_tokens,
                    "history_turns": eval_ctx.history_turns,
                    "has_code_or_json": eval_ctx.has_code_or_json,
                    "user_tier": eval_ctx.user_tier,
                    "error_rates": dict(eval_ctx.current_error_rate),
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

    stress_ms = {"50kb": stress_by_size[50_000], "800kb": stress_by_size[800_000]}
    for label, val_ms in stress_ms.items():
        if val_ms >= MAX_STRESS_LATENCY_MS:
            return (
                1,
                {
                    "error": (
                        f"Large-prompt ({label}) latency {val_ms:.4f} ms >= "
                        f"{MAX_STRESS_LATENCY_MS} ms limit"
                    ),
                    "avg_score": -9999.0,
                    "stress_latency_ms": {k: round(v, 5) for k, v in stress_ms.items()},
                },
                [],
                [],
            )

    def _paired_ci95(diffs: list[float], mean_diff: float) -> list[float]:
        if n > 1:
            var_diff = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
            se_diff = math.sqrt(var_diff / n)
        else:
            se_diff = 0.0
        return [round(mean_diff - 1.96 * se_diff, 6), round(mean_diff + 1.96 * se_diff, 6)]

    avg_score = total_score / n
    fmid_avg = total_filter_mid_score / n
    mean_gain_fmid = avg_score - fmid_avg
    ci95_fmid = _paired_ci95(diffs_vs_filter_mid, mean_gain_fmid)
    cost_delta_fmid_pct = (
        (total_cost - total_filter_mid_cost) / total_filter_mid_cost * 100.0
        if total_filter_mid_cost > 0
        else 0.0
    )
    cost_ratio_fmid = total_cost / total_filter_mid_cost if total_filter_mid_cost > 0 else 1.0

    struct_avg = total_struct_score / n
    mean_gain_struct = avg_score - struct_avg
    ci95_struct = _paired_ci95(diffs_vs_struct, mean_gain_struct)
    cost_delta_struct_pct = (
        (total_cost - total_struct_cost) / total_struct_cost * 100.0
        if total_struct_cost > 0
        else 0.0
    )

    cost_savings_pct = (
        (1.0 - (total_cost / total_strong_cost)) * 100.0 if total_strong_cost > 0 else 0.0
    )
    summary: dict[str, Any] = {
        "split": split,
        "router": _format_router_label(router_path),
        "n_records": n,
        "loc": loc,
        "avg_score": round(avg_score, 6),
        "filter_mid_baseline_score": round(fmid_avg, 6),
        "gain_vs_filter_mid": round(mean_gain_fmid, 6),
        "gain_vs_filter_mid_ci95": ci95_fmid,
        "cost_delta_vs_filter_mid_pct": round(cost_delta_fmid_pct, 2),
        "cost_ratio_vs_filter_mid": round(cost_ratio_fmid, 4),
        "structure_only_baseline_score": round(struct_avg, 6),
        "gain_vs_structure_only": round(mean_gain_struct, 6),
        "gain_vs_structure_only_ci95": ci95_struct,
        "cost_delta_vs_structure_only_pct": round(cost_delta_struct_pct, 2),
        "quality_pass_rate": round(total_quality / n, 6),
        "cost_savings_pct": round(cost_savings_pct, 2),
        "tier_dist": {t: round(tier_counts[t] / n * 100.0, 2) for t in TIERS},
        "tier_counts": tier_counts,
        "unconstrained_count": unconstrained_count,
        "unconstrained_tier_counts": unconstrained_tier_counts,
        "unconstrained_tier_dist": {
            t: round(unconstrained_tier_counts[t] / unconstrained_count * 100.0, 2)
            if unconstrained_count > 0
            else 0.0
            for t in TIERS
        },
        "sla_violation_rate": round(sla_violations / n, 6),
        "sla_violations": sla_violations,
        "err_violation_rate": round(err_violations / n, 6),
        "err_violations": err_violations,
        "avg_latency_ms": round(avg_latency_ms, 5),
        "p95_latency_ms": round(p95_latency_ms, 5),
        "stress_50kb_ms": round(stress_ms["50kb"], 5),
        "stress_800kb_ms": round(stress_ms["800kb"], 5),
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
    parser.add_argument("--timeout", type=float, default=SANDBOX_TIMEOUT_S, help="Sandbox worker timeout (s)")
    parser.add_argument("--json", action="store_true", help="Output aggregate metrics as JSON")
    args = parser.parse_args()

    router_path = Path(args.router)
    if not router_path.is_absolute():
        router_path = (Path.cwd() / router_path).resolve()
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = (Path.cwd() / data_dir).resolve()

    code, summary, under_top5, over_top5 = evaluate(
        args.split, router_path, data_dir, timeout_s=args.timeout
    )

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
        print(json.dumps(summary, indent=2))
        sys.exit(0)

    ci_lo, ci_hi = summary["gain_vs_filter_mid_ci95"]
    s_lo, s_hi = summary["gain_vs_structure_only_ci95"]
    print(f"=== Evaluation Report: split={summary['split']} | router={summary['router']} ===")
    print(f"  Records             : {summary['n_records']}")
    print(f"  Router LOC          : {summary['loc']} / {MAX_LOC}")
    print(f"  Avg Score           : {summary['avg_score']:.4f}")
    print(
        f"  Filter-Mid Baseline : {summary['filter_mid_baseline_score']:.4f} | "
        f"Gain: {summary['gain_vs_filter_mid']:+.4f} (95% CI: [{ci_lo:+.4f}, {ci_hi:+.4f}]) | "
        f"Cost: {summary['cost_delta_vs_filter_mid_pct']:+.2f}% ({summary['cost_ratio_vs_filter_mid']:.2f}x)"
    )
    print(
        f"  Struct-Only Baseline: {summary['structure_only_baseline_score']:.4f} | "
        f"Gain: {summary['gain_vs_structure_only']:+.4f} (95% CI: [{s_lo:+.4f}, {s_hi:+.4f}]) | "
        f"Cost: {summary['cost_delta_vs_structure_only_pct']:+.2f}%"
    )
    print(f"  Quality Pass Rate   : {summary['quality_pass_rate'] * 100:.2f}%")
    print(f"  Cost Savings        : {summary['cost_savings_pct']:.2f}% vs always-strong")
    print(
        f"  Tier Distribution   : cheap={summary['tier_dist']['cheap']:.1f}% "
        f"| mid={summary['tier_dist']['mid']:.1f}% | strong={summary['tier_dist']['strong']:.1f}%"
    )
    print(
        f"  Unconstrained Dist  : cheap={summary['unconstrained_tier_dist']['cheap']:.1f}% "
        f"| mid={summary['unconstrained_tier_dist']['mid']:.1f}% "
        f"| strong={summary['unconstrained_tier_dist']['strong']:.1f}% "
        f"(n={summary['unconstrained_count']}/{summary['n_records']}, no SLA/outage penalty)"
    )
    print(
        f"  SLA Violations      : {summary['sla_violations']}/{summary['n_records']} "
        f"({summary['sla_violation_rate'] * 100:.2f}%)"
    )
    print(
        f"  Error Violations    : {summary['err_violations']}/{summary['n_records']} "
        f"({summary['err_violation_rate'] * 100:.2f}%)"
    )
    print(
        f"  Route Latency       : avg={summary['avg_latency_ms']:.4f} ms | "
        f"p95={summary['p95_latency_ms']:.4f} ms (limit < {MAX_AVG_LATENCY_MS:.1f} ms)"
    )
    print(
        f"  Large-Prompt Probe  : 50KB={summary['stress_50kb_ms']:.4f} ms | "
        f"800KB={summary['stress_800kb_ms']:.4f} ms (limit < {MAX_STRESS_LATENCY_MS:.1f} ms)"
    )

    if args.split == "dev":
        _print_case_block("Top 5 Under-routing", under_top5)
        _print_case_block("Top 5 Over-routing", over_top5)


if __name__ == "__main__":
    main()
