"""Contract, AST, determinism, latency, and anti-overfit tests."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import get_args

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval as evaluator
import router
from schema import TIERS, RequestContext, Tier

PYTHON_BIN = "python3"


def _load_dev_contexts() -> list[RequestContext]:
    dev_path = ROOT / "data" / "dev.jsonl"
    contexts: list[RequestContext] = []
    with dev_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                contexts.append(RequestContext.from_dict(rec["context"]))
    return contexts


def _edge_case_contexts() -> list[RequestContext]:
    return [
        RequestContext("", 0, 0, False, "free", 100, {"cheap": 0.0, "mid": 0.0, "strong": 0.0}),
        RequestContext("x " * 500, 10000, 50, True, "paid", 10000, {"cheap": 0.0, "mid": 0.0, "strong": 0.0}),
        RequestContext("Tối ưu hóa thuật toán song song", 400, 10, True, "paid", 500, {"cheap": 0.5, "mid": 0.4, "strong": 0.6}),
        RequestContext("Simple hello", 10, 0, False, "free", 300, {"cheap": 0.11, "mid": 0.02, "strong": 0.01}),
        RequestContext("Check JSON", 30, 0, True, "free", 800, {"cheap": 0.099, "mid": 0.01, "strong": 0.01}),
    ]


def test_schema_contract() -> None:
    assert dataclasses.is_dataclass(RequestContext)
    assert RequestContext.__dataclass_params__.frozen is True
    expected_fields = {
        "prompt_text",
        "prompt_tokens",
        "history_turns",
        "has_code_or_json",
        "user_tier",
        "sla_max_ms",
        "current_error_rate",
    }
    actual_fields = {f.name for f in dataclasses.fields(RequestContext)}
    assert actual_fields == expected_fields
    assert set(get_args(Tier)) == set(TIERS) == {"cheap", "mid", "strong"}
    assert (ROOT / "data" / "dev.jsonl").exists()
    assert (ROOT / "data" / "val.jsonl").exists()
    assert (ROOT / "data" / "holdout.jsonl").exists()


def test_router_ast_and_loc() -> None:
    violations = evaluator.validate_router_ast(ROOT / "router.py")
    assert violations == [], f"Unexpected AST violations: {violations}"
    lines = (ROOT / "router.py").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 150


def test_ast_validator_rejects_violations(tmp_path: Path) -> None:
    cases = {
        "numpy.py": "import numpy\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return 'mid'\n",
        "os_imp.py": "import os\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return 'mid'\n",
        "pathlib_imp.py": "from pathlib import Path\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return 'mid'\n",
        "urllib_imp.py": "import urllib.request\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return 'mid'\n",
        "random_imp.py": "import random\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return 'mid'\n",
        "open_call.py": "from schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    open('x')\n    return 'mid'\n",
        "eval_call.py": "from schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return eval(\"'mid'\")\n",
        "dunder_imp.py": "from schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    __import__('os')\n    return 'mid'\n",
        "dunder_attr.py": "from schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    _ = ctx.__class__\n    return 'mid'\n",
        "no_route.py": "from schema import RequestContext, Tier\ndef choose(ctx: RequestContext) -> Tier:\n    return 'mid'\n",
        "too_long.py": (
            "from schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n"
            + "    x = 1\n" * 148
            + "    return 'mid'\n"
        ),
    }
    for name, src in cases.items():
        p = tmp_path / name
        p.write_text(src, encoding="utf-8")
        assert evaluator.validate_router_ast(p), f"Validator failed to reject {name}"


def test_router_determinism_and_valid_tiers() -> None:
    contexts = _load_dev_contexts() + _edge_case_contexts()
    assert len(contexts) >= 500
    for ctx in contexts:
        out1 = router.route(ctx)
        out2 = router.route(ctx)
        assert out1 in TIERS
        assert out1 == out2


def test_router_latency_under_2ms() -> None:
    contexts = _load_dev_contexts()
    t0 = time.perf_counter()
    for ctx in contexts:
        router.route(ctx)
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / len(contexts)
    assert avg_ms < 2.0, f"Average latency {avg_ms:.4f} ms >= 2.0 ms"


def test_eval_scoring_formula() -> None:
    gt = {
        "cheap": {"quality": 0.0, "cost_usd": 0.001, "latency_ms": 300},
        "mid": {"quality": 1.0, "cost_usd": 0.005, "latency_ms": 900},
        "strong": {"quality": 1.0, "cost_usd": 0.020, "latency_ms": 1800},
    }
    # Normal pass on mid
    ctx_ok = RequestContext("p", 100, 0, False, "free", 1000, {"cheap": 0.01, "mid": 0.05, "strong": 0.01})
    s_ok = evaluator.score_request(ctx_ok, gt, "mid")
    assert abs(s_ok["score"] - (1.0 - 0.3 * (0.005 / 0.020))) < 1e-9

    # Borderline error rate (exactly 0.1) incurs NO penalty
    ctx_edge = RequestContext("p", 100, 0, False, "free", 1000, {"cheap": 0.01, "mid": 0.1, "strong": 0.01})
    s_edge = evaluator.score_request(ctx_edge, gt, "mid")
    assert s_edge["penalty"] == 0.0

    # SLA breach (-2.0)
    ctx_sla = RequestContext("p", 100, 0, False, "free", 800, {"cheap": 0.01, "mid": 0.01, "strong": 0.01})
    s_sla = evaluator.score_request(ctx_sla, gt, "mid")
    assert abs(s_sla["penalty"] - 2.0) < 1e-9

    # Error-rate breach (-3.0)
    ctx_err = RequestContext("p", 100, 0, False, "free", 1200, {"cheap": 0.01, "mid": 0.15, "strong": 0.01})
    s_err = evaluator.score_request(ctx_err, gt, "mid")
    assert abs(s_err["penalty"] - 3.0) < 1e-9

    # Dual breach (-5.0)
    ctx_both = RequestContext("p", 100, 0, False, "free", 1500, {"cheap": 0.01, "mid": 0.01, "strong": 0.25})
    s_both = evaluator.score_request(ctx_both, gt, "strong")
    assert abs(s_both["score"] - (1.0 - 0.3 - 5.0)) < 1e-9


def test_eval_cli_rejects_bad_router(tmp_path: Path) -> None:
    bad_cases = {
        "bad_import.py": "import os\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return 'cheap'\n",
        "bad_loc.py": (
            "from schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n"
            + "    a = 0\n" * 149
            + "    return 'cheap'\n"
        ),
        "bad_crash.py": "from schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    raise ValueError('boom')\n",
    }
    for name, src in bad_cases.items():
        p = tmp_path / name
        p.write_text(src, encoding="utf-8")
        proc = subprocess.run(
            [PYTHON_BIN, str(ROOT / "eval.py"), "--split", "dev", "--router", str(p)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, f"{name} should fail eval.py"
        assert "-9999" in (proc.stdout + proc.stderr), f"{name} missing -9999 score"


def test_eval_val_hides_individual_errors() -> None:
    proc = subprocess.run(
        [PYTHON_BIN, str(ROOT / "eval.py"), "--split", "val", "--router", str(ROOT / "router.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Under-routing" not in proc.stdout
    assert "Over-routing" not in proc.stdout
    assert "val_" not in proc.stdout
    assert "Avg Score" in proc.stdout
