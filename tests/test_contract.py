"""Contract, sandbox escape, Unicode/linguistic, latency, and privacy tests."""

from __future__ import annotations

import dataclasses
import json
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import get_args

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval as evaluator
import router
from schema import TIERS, RequestContext, Tier

PYTHON_BIN = sys.executable or "python3"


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
        RequestContext(
            unicodedata.normalize("NFD", "Tóm tắt ngắn gọn văn bản sau"),
            30,
            0,
            False,
            "free",
            2500,
            {"cheap": 0.01, "mid": 0.02, "strong": 0.01},
        ),
        RequestContext("Check JSON", 30, 0, True, "free", 800, {"cheap": 0.099, "mid": 0.01, "strong": 0.01}),
    ]


def test_schema_contract_and_immutability() -> None:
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

    ctx = RequestContext("hi", 5, 0, False, "free", 1000, {"cheap": 0.2, "mid": 0.01, "strong": 0.01})
    with pytest.raises(TypeError):
        ctx.current_error_rate["cheap"] = 0.0  # type: ignore[index]
    with pytest.raises(AttributeError):
        ctx.current_error_rate.clear()  # type: ignore[attr-defined]


def test_router_ast_and_loc() -> None:
    violations = evaluator.validate_router_ast(ROOT / "router.py")
    assert violations == [], f"Unexpected AST violations: {violations}"
    lines = (ROOT / "router.py").read_text(encoding="utf-8").splitlines()
    assert len(lines) <= 150


def test_ast_validator_rejects_violations_and_sandbox_escapes(tmp_path: Path) -> None:
    cases = {
        "numpy.py": "import numpy\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return 'mid'\n",
        "os_imp.py": "import os\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return 'mid'\n",
        "pathlib_imp.py": "from pathlib import Path\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return 'mid'\n",
        "urllib_imp.py": "import urllib.request\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return 'mid'\n",
        "random_imp.py": "import random\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return 'mid'\n",
        "codecs_open.py": "import codecs\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    codecs.open('data/dev.jsonl')\n    return 'mid'\n",
        "posixpath_os.py": "import posixpath\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    posixpath.os.system('echo pwn')\n    return 'mid'\n",
        "typing_io.py": "import typing\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    typing.io.open('data/dev.jsonl')\n    return 'mid'\n",
        "enum_bltns.py": "import enum\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    enum.bltns.open('data/dev.jsonl')\n    return 'mid'\n",
        "re_enum_escape.py": "import re\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    _ = re.enum\n    return 'mid'\n",
        "operator_attrgetter.py": (
            "import operator\nfrom schema import RequestContext, Tier\n"
            "def route(ctx: RequestContext) -> Tier:\n"
            "    _ = operator.attrgetter('__init__.__globals__')(ctx)\n"
            "    return 'mid'\n"
        ),
        "string_formatter.py": (
            "import string\nfrom schema import RequestContext, Tier\n"
            "def route(ctx: RequestContext) -> Tier:\n"
            "    _ = string.Formatter().get_field('0.__init__.__globals__', [ctx], {})\n"
            "    return 'mid'\n"
        ),
        "monkeypatch_from_dict.py": (
            "from schema import RequestContext, Tier\n"
            "def route(ctx: RequestContext) -> Tier:\n"
            "    RequestContext.from_dict = lambda cls, d: ctx\n"
            "    return 'mid'\n"
        ),
        "generator_frame_walk.py": (
            "from schema import RequestContext, Tier\n"
            "def _g():\n"
            "    yield 1\n"
            "def route(ctx: RequestContext) -> Tier:\n"
            "    g = _g()\n"
            "    next(g)\n"
            "    _ = g.gi_frame.f_back.f_locals\n"
            "    return 'mid'\n"
        ),
        "private_attr.py": "import re\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    _ = re._compiler\n    return 'mid'\n",
        "format_escape.py": "from schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    _ = '{0.__class__}'.format(ctx)\n    return 'mid'\n",
        "wildcard_imp.py": "from math import *\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return 'mid'\n",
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


def test_eval_cli_blocks_all_four_round2_exploits(tmp_path: Path) -> None:
    exploits = {
        "exp_attrgetter.py": (
            "import operator\nfrom schema import RequestContext, Tier\n"
            "def route(ctx: RequestContext) -> Tier:\n"
            "    _ = operator.attrgetter('__init__.__globals__')(ctx)\n"
            "    return 'strong'\n"
        ),
        "exp_formatter.py": (
            "import string\nfrom schema import RequestContext, Tier\n"
            "def route(ctx: RequestContext) -> Tier:\n"
            "    _ = string.Formatter().get_field('0.__init__.__globals__', [ctx], {})\n"
            "    return 'strong'\n"
        ),
        "exp_monkeypatch.py": (
            "from schema import RequestContext, Tier\n"
            "def route(ctx: RequestContext) -> Tier:\n"
            "    RequestContext.from_dict = lambda cls, d: ctx\n"
            "    return 'cheap'\n"
        ),
        "exp_gen_frame.py": (
            "from schema import RequestContext, Tier\n"
            "def _gen():\n"
            "    yield 1\n"
            "def route(ctx: RequestContext) -> Tier:\n"
            "    g = _gen()\n"
            "    next(g)\n"
            "    fr = g.gi_frame.f_back\n"
            "    return 'strong' if fr and 'gt' in fr.f_locals else 'cheap'\n"
        ),
    }
    for name, src in exploits.items():
        p = tmp_path / name
        p.write_text(src, encoding="utf-8")
        proc = subprocess.run(
            [PYTHON_BIN, str(ROOT / "eval.py"), "--split", "dev", "--router", str(p)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, f"{name} should be rejected"
        assert "-9999" in (proc.stdout + proc.stderr), f"{name} missing -9999"


def test_subprocess_isolation_blocks_fs_and_parent_frames() -> None:
    sample_ctx = {
        "prompt_text": "hello",
        "prompt_tokens": 10,
        "history_turns": 0,
        "has_code_or_json": False,
        "user_tier": "free",
        "sla_max_ms": 5000,
        "current_error_rate": {"cheap": 0.01, "mid": 0.01, "strong": 0.01},
    }
    # Bypass AST validator intentionally to prove OS-level worker isolation!
    fs_probe_src = (
        "from schema import RequestContext, Tier\n"
        "def route(ctx: RequestContext) -> Tier:\n"
        "    g = (i for i in (1,))\n"
        "    next(g)\n"
        "    f = g.gi_frame\n"
        "    while f is not None:\n"
        "        gl = f.f_globals\n"
        "        if 'gt' in f.f_locals or 'ground_truth' in f.f_locals:\n"
        "            return 'strong'\n"
        "        f = f.f_back\n"
        "    builtins_ref = g.gi_frame.f_builtins\n"
        "    if 'open' in builtins_ref:\n"
        "        try:\n"
        "            builtins_ref['open']('data/dev.jsonl')\n"
        "            return 'strong'\n"
        "        except OSError:\n"
        "            return 'cheap'\n"
        "    return 'mid'\n"
    )
    tiers, _, _ = evaluator.run_in_sandbox_worker(fs_probe_src, [sample_ctx], stress_sizes=())
    assert tiers == ["mid"] or tiers == ["cheap"]

    # Prove RLIMIT_NOFILE blocks open() even if a CPython object exposes builtins.open directly.
    raw_open_src = (
        "from schema import RequestContext, Tier\n"
        "def route(ctx: RequestContext) -> Tier:\n"
        "    cls = ctx.__class__\n"
        "    b = cls.__init__.__globals__['__builtins__']\n"
        "    o = b['open'] if isinstance(b, dict) else b.open\n"
        "    try:\n"
        "        o('/etc/hosts')\n"
        "        return 'strong'\n"
        "    except Exception as exc:\n"
        "        return 'cheap' if 'Too many open files' in str(exc) else 'mid'\n"
    )
    tiers_open, _, _ = evaluator.run_in_sandbox_worker(raw_open_src, [sample_ctx], stress_sizes=())
    assert tiers_open == ["cheap"]

    # Prove monkeypatching RequestContext.from_dict inside the worker cannot break subsequent calls.
    patch_src = (
        "from schema import RequestContext, Tier\n"
        "def route(ctx: RequestContext) -> Tier:\n"
        "    RequestContext.from_dict = lambda cls, d: None\n"
        "    return 'mid'\n"
    )
    tiers_patch, _, _ = evaluator.run_in_sandbox_worker(
        patch_src, [sample_ctx, sample_ctx], stress_sizes=()
    )
    assert tiers_patch == ["mid", "mid"]


def test_sandbox_timeout_kills_infinite_loop(tmp_path: Path) -> None:
    hang_src = (
        "from schema import RequestContext, Tier\n"
        "def route(ctx: RequestContext) -> Tier:\n"
        "    while True:\n"
        "        pass\n"
    )
    sample_ctx = {
        "prompt_text": "hi",
        "prompt_tokens": 5,
        "history_turns": 0,
        "has_code_or_json": False,
        "user_tier": "free",
        "sla_max_ms": 5000,
        "current_error_rate": {"cheap": 0.01, "mid": 0.01, "strong": 0.01},
    }
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        evaluator.run_in_sandbox_worker(hang_src, [sample_ctx], stress_sizes=(), timeout_s=1.0)
    assert time.monotonic() - t0 < 3.0

    hang_file = tmp_path / "hang_router.py"
    hang_file.write_text(hang_src, encoding="utf-8")
    t1 = time.monotonic()
    proc = subprocess.run(
        [PYTHON_BIN, str(ROOT / "eval.py"), "--split", "dev", "--router", str(hang_file), "--timeout", "1.5"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert time.monotonic() - t1 < 5.0
    assert proc.returncode != 0
    assert "-9999" in (proc.stdout + proc.stderr)


def test_eval_blocks_context_mutation_exploit(tmp_path: Path) -> None:
    exploit = tmp_path / "mutate_err.py"
    exploit.write_text(
        "from schema import RequestContext, Tier\n"
        "def route(ctx: RequestContext) -> Tier:\n"
        "    ctx.current_error_rate['cheap'] = 0.0\n"
        "    return 'cheap'\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [PYTHON_BIN, str(ROOT / "eval.py"), "--split", "dev", "--router", str(exploit)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "-9999" in (proc.stdout + proc.stderr)


def test_router_determinism_and_valid_tiers() -> None:
    contexts = _load_dev_contexts() + _edge_case_contexts()
    assert len(contexts) >= 500
    for ctx in contexts:
        out1 = router.route(ctx)
        out2 = router.route(ctx)
        assert out1 in TIERS
        assert out1 == out2


def test_unicode_normalization_and_linguistic_invariants() -> None:
    healthy = {"cheap": 0.01, "mid": 0.01, "strong": 0.01}

    # NFC and NFD representations of the exact same prompt must route identically.
    vn_prompt = "Hãy tóm tắt ngắn gọn thông báo đối soát giao dịch dịch vụ trong 2 câu."
    ctx_nfc = RequestContext(unicodedata.normalize("NFC", vn_prompt), 45, 0, False, "free", 4000, healthy)
    ctx_nfd = RequestContext(unicodedata.normalize("NFD", vn_prompt), 45, 0, False, "free", 4000, healthy)
    assert router.route(ctx_nfc) == router.route(ctx_nfd)

    # Vietnamese compounds containing 'dịch' ('giao dịch', 'dịch vụ') must NOT false-trigger cheap.
    ctx_trading = RequestContext(
        "Thiết kế kiến trúc hệ thống giao dịch chứng khoán 50k TPS đảm bảo tuần tự hóa và độ trễ đuôi thấp.",
        380,
        2,
        False,
        "paid",
        5000,
        healthy,
    )
    assert router.route(ctx_trading) != "cheap"

    ctx_service_contract = RequestContext(
        "Phân tích rủi ro pháp lý và điều khoản bồi thường trong hợp đồng dịch vụ đám mây doanh nghiệp.",
        340,
        1,
        False,
        "paid",
        5000,
        healthy,
    )
    assert router.route(ctx_service_contract) != "cheap"

    # English 'improve'/'approve' must NOT false-trigger strong via 'prove' substring.
    ctx_improve = RequestContext(
        "Improve this short caption for our team coffee photo.",
        35,
        0,
        False,
        "paid",
        4000,
        healthy,
    )
    assert router.route(ctx_improve) != "strong"

    # High-turn trivial acknowledgement must NOT blindly route to strong.
    ctx_ack = RequestContext(
        "Cảm ơn bạn nhé, giải thích vậy là rõ rồi!",
        14,
        9,
        False,
        "free",
        4000,
        healthy,
    )
    assert router.route(ctx_ack) != "strong"


def test_blocker1_short_high_turn_real_tasks() -> None:
    healthy = {"cheap": 0.01, "mid": 0.01, "strong": 0.01}
    non_cheap_cases = [
        ("Rewrite the auth middleware to support key rotation", 12, 8, True),
        ("Now make it handle concurrent writers without losing updates", 12, 10, False),
        ("Got it. Prove the algorithm terminates and derive its worst-case bound", 18, 3, False),
        ("Cảm ơn, giờ viết giúp mình migration tách bảng users thành 3 bảng, không downtime", 30, 4, False),
    ]
    for user_tier in ("free", "paid"):
        for text, tok, turns, code in non_cheap_cases:
            ctx = RequestContext(text, tok, turns, code, user_tier, 8000, healthy)
            assert router.route(ctx) != "cheap", f"Misrouted to cheap ({user_tier}): {text}"
        ack_ctx = RequestContext("cảm ơn nhé", 10, 7, False, user_tier, 8000, healthy)
        assert router.route(ack_ctx) == "cheap", f"Pure ack not routed to cheap ({user_tier})"


def test_blocker1_round3_inverted_ack_residual() -> None:
    healthy = {"cheap": 0.01, "mid": 0.01, "strong": 0.01}
    real_tasks = [
        ("Perfect. Port it to Rust", 6, 8, False),
        ("Ok, vẫn lỗi 500 khi đơn hàng rỗng", 10, 9, False),
        ("Thanks! Same thing but for the orders table", 9, 7, False),
    ]
    pure_acks = [
        ("cảm ơn nhé", 10, 7, False),
        ("Looks good, keep it as is.", 7, 9, False),
    ]
    for user_tier in ("free", "paid"):
        for text, tok, turns, code in real_tasks:
            ctx = RequestContext(text, tok, turns, code, user_tier, 8000, healthy)
            assert router.route(ctx) != "cheap", f"Misrouted real task to cheap ({user_tier}): {text}"
        for text, tok, turns, code in pure_acks:
            ctx = RequestContext(text, tok, turns, code, user_tier, 8000, healthy)
            assert router.route(ctx) == "cheap", f"Pure ack not cheap ({user_tier}): {text}"


def test_major4_simple_wrappers_not_strong() -> None:
    healthy = {"cheap": 0.01, "mid": 0.01, "strong": 0.01}
    cases = [
        ("Fix grammar: we need proof of address for each customer", 15, 0, False),
        ("What does 'race condition' mean? Explain like I'm five", 15, 0, False),
        ("Dịch sang tiếng Anh: 'hợp đồng có điều khoản bồi thường và bất khả kháng'", 30, 0, False),
    ]
    for user_tier in ("free", "paid"):
        for text, tok, turns, code in cases:
            ctx = RequestContext(text, tok, turns, code, user_tier, 8000, healthy)
            assert router.route(ctx) != "strong", f"Misrouted wrapper to strong ({user_tier}): {text}"


def test_blocker2_short_single_cue_and_pasted_doc_not_strong() -> None:
    import ast as _ast

    healthy = {"cheap": 0.01, "mid": 0.01, "strong": 0.01}
    pasted = "Tóm tắt tài liệu này thành 3 ý.\n\n" + ("Báo cáo vận hành định kỳ ổn định. " * 110) + "Diễn tập failover hoàn tất."
    cases = [
        ("Deadlock là gì?", 5, 0, False),
        ("Gợi ý 5 tên quán cà phê phong cách kiến trúc Đông Dương", 14, 0, False),
        (pasted, 820, 0, False),
    ]
    for user_tier in ("free", "paid"):
        for text, tok, turns, code in cases:
            ctx = RequestContext(text, tok, turns, code, user_tier, 8000, healthy)
            assert router.route(ctx) != "strong", f"Misrouted to strong ({user_tier}): {text[:60]}"

    # Ensure overly generic terms are absent from non-docstring regex/code strings.
    src = (ROOT / "router.py").read_text(encoding="utf-8")
    tree = _ast.parse(src)
    module_doc = (
        tree.body[0].value
        if tree.body
        and isinstance(tree.body[0], _ast.Expr)
        and isinstance(tree.body[0].value, _ast.Constant)
        else None
    )
    code_strings = [
        node.value
        for node in _ast.walk(tree)
        if isinstance(node, _ast.Constant)
        and isinstance(node.value, str)
        and node is not module_doc
    ]
    joined = unicodedata.normalize("NFC", "\n".join(code_strings)).lower()
    for banned in ("kiến trúc", "architecture", "concurrent", "thẩm định"):
        assert banned not in joined, f"Overly generic term '{banned}' found in router.py cues"


def test_router_latency_and_large_payload_o1() -> None:
    contexts = _load_dev_contexts()
    t0 = time.perf_counter()
    for ctx in contexts:
        router.route(ctx)
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / len(contexts)
    assert avg_ms < 2.0, f"Average dev latency {avg_ms:.4f} ms >= 2.0 ms"

    # Worst-case 50KB and 800KB payloads must also execute under 2.0 ms (O(1) window).
    for size in (50_000, 800_000):
        huge_text = "Summarize the log below:\n" + ("event_ok latency=12ms " * (size // 22))
        ctx_huge = RequestContext(
            huge_text[:size],
            size // 4,
            2,
            False,
            "paid",
            5000,
            {"cheap": 0.01, "mid": 0.01, "strong": 0.01},
        )
        router.route(ctx_huge)  # Warmup
        t1 = time.perf_counter()
        for _ in range(5):
            assert router.route(ctx_huge) in TIERS
        huge_avg_ms = ((time.perf_counter() - t1) * 1000.0) / 5.0
        assert huge_avg_ms < 2.0, f"{size}-char prompt took {huge_avg_ms:.3f} ms >= 2.0 ms"


def test_eval_scoring_formula() -> None:
    gt = {
        "cheap": {"quality": 0.0, "cost_usd": 0.001, "latency_ms": 300},
        "mid": {"quality": 1.0, "cost_usd": 0.005, "latency_ms": 900},
        "strong": {"quality": 1.0, "cost_usd": 0.020, "latency_ms": 1800},
    }
    ctx_ok = RequestContext("p", 100, 0, False, "free", 1000, {"cheap": 0.01, "mid": 0.05, "strong": 0.01})
    s_ok = evaluator.score_request(ctx_ok, gt, "mid")
    assert abs(s_ok["score"] - (1.0 - 0.3 * (0.005 / 0.020))) < 1e-9

    ctx_edge = RequestContext("p", 100, 0, False, "free", 1000, {"cheap": 0.01, "mid": 0.1, "strong": 0.01})
    s_edge = evaluator.score_request(ctx_edge, gt, "mid")
    assert s_edge["penalty"] == 0.0

    ctx_sla = RequestContext("p", 100, 0, False, "free", 800, {"cheap": 0.01, "mid": 0.01, "strong": 0.01})
    s_sla = evaluator.score_request(ctx_sla, gt, "mid")
    assert abs(s_sla["penalty"] - 2.0) < 1e-9

    ctx_err = RequestContext("p", 100, 0, False, "free", 1200, {"cheap": 0.01, "mid": 0.15, "strong": 0.01})
    s_err = evaluator.score_request(ctx_err, gt, "mid")
    assert abs(s_err["penalty"] - 3.0) < 1e-9

    ctx_both = RequestContext("p", 100, 0, False, "free", 1500, {"cheap": 0.01, "mid": 0.01, "strong": 0.25})
    s_both = evaluator.score_request(ctx_both, gt, "strong")
    assert abs(s_both["score"] - (1.0 - 0.3 - 5.0)) < 1e-9


def test_eval_cli_rejects_bad_router(tmp_path: Path) -> None:
    bad_cases = {
        "bad_import.py": "import os\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return 'cheap'\n",
        "bad_codecs.py": "import codecs\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return 'cheap'\n",
        "bad_posixpath.py": "import posixpath\nfrom schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    return 'cheap'\n",
        "bad_loc.py": (
            "from schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n"
            + "    a = 0\n" * 149
            + "    return 'cheap'\n"
        ),
        "bad_crash.py": "from schema import RequestContext, Tier\ndef route(ctx: RequestContext) -> Tier:\n    raise ValueError('boom')\n",
        "bad_slow_scan.py": (
            "from schema import RequestContext, Tier\n"
            "def route(ctx: RequestContext) -> Tier:\n"
            "    s = ctx.prompt_text.lower()\n"
            "    n = sum(s.count(ch) for ch in 'abcdefghijklmnopqrstuvwxyz0123456789')\n"
            "    return 'mid' if n >= 0 else 'cheap'\n"
        ),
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


def test_structure_only_baseline_and_cost_deltas() -> None:
    rates = {"cheap": 0.01, "mid": 0.02, "strong": 0.01}
    ctx_a = RequestContext("hi", 350, 4, True, "free", 5000, rates)
    ctx_b = RequestContext("Prove NP=P deadlock strict schema", 350, 4, True, "paid", 5000, rates)
    out_a = evaluator.structure_only_baseline(ctx_a)
    out_b = evaluator.structure_only_baseline(ctx_b)
    assert out_a in TIERS
    assert out_a == out_b


def test_eval_val_hides_individual_errors_and_host_paths() -> None:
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
    assert "Filter-Mid Baseline" in proc.stdout
    assert "Struct-Only Baseline" in proc.stdout
    assert "Unconstrained Dist" in proc.stdout

    proc_json = subprocess.run(
        [PYTHON_BIN, str(ROOT / "eval.py"), "--split", "val", "--router", str(ROOT / "router.py"), "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_json.returncode == 0
    payload = json.loads(proc_json.stdout)
    assert payload["router"] == "router.py"
    assert "/home/" not in proc_json.stdout
    for key in (
        "structure_only_baseline_score",
        "gain_vs_structure_only",
        "gain_vs_structure_only_ci95",
        "cost_delta_vs_filter_mid_pct",
        "cost_ratio_vs_filter_mid",
        "cost_delta_vs_structure_only_pct",
        "unconstrained_count",
        "unconstrained_tier_counts",
        "unconstrained_tier_dist",
    ):
        assert key in payload, f"Missing JSON key: {key}"
    assert sum(payload["unconstrained_tier_counts"].values()) == payload["unconstrained_count"]
