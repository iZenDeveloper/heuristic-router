"""Layout-invariance and multi-paragraph routing tests (outside locked checksums)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval as evaluator
import router
from schema import RequestContext


def test_round4_layout_and_wrapper_cases() -> None:
    healthy = {"cheap": 0.01, "mid": 0.01, "strong": 0.01}

    must_be_strong = [
        (
            "Hi Claude,\n\nProve that this lock-free queue is linearizable, and give a formal proof of progress.",
            90,
            0,
            True,
        ),
        (
            ("def worker(q):\n    return q.get()\n" * 40)
            + "\n\nThe code above deadlocks under load; find the root cause and prove the lock-free fix.",
            420,
            0,
            True,
        ),
        (
            "Why does this deadlock?\n\n" + ("async def step():\n    await lock.acquire()\n" * 80),
            800,
            0,
            True,
        ),
        (
            "What is the root cause of this intermittent deadlock, and which lock ordering provably prevents it across retries?",
            150,
            0,
            False,
        ),
    ]
    doc_tail = ("Weekly check stable. " * 60) + "Quarterly failover drill passed with zero deadlock."
    must_not_be_strong = [
        ("Summarize this in 3 bullets:\n" + doc_tail, 420, 0, False),
        ("Summarize this in 3 bullets:\r\n\r\n" + doc_tail, 420, 0, False),
    ]

    for user_tier in ("free", "paid"):
        for text, tok, turns, code in must_be_strong:
            ctx = RequestContext(text, tok, turns, code, user_tier, 8000, healthy)
            assert router.route(ctx) == "strong", f"Expected strong ({user_tier}): {text[:80]!r}"
        for text, tok, turns, code in must_not_be_strong:
            ctx = RequestContext(text, tok, turns, code, user_tier, 8000, healthy)
            assert router.route(ctx) in ("cheap", "mid"), f"Unexpected strong ({user_tier}): {text[:80]!r}"


def test_layout_invariance_dev_and_val() -> None:
    """Four layout perturbations must not degrade dev or val avg score by > 0.01."""
    transforms: dict[str, Callable[[str], str]] = {
        "original": lambda t: t,
        "greeting_prefix": lambda t: "Hi there,\n\n" + t,
        "doc_before_inst": lambda t: f"{t.split(chr(10)*2, 1)[1]}\n\n{t.split(chr(10)*2, 1)[0]}" if "\n\n" in t else t,
        "single_newline": lambda t: t.replace("\n\n", "\n"),
    }

    for split in ("dev", "val"):
        records = [
            json.loads(line)
            for line in (ROOT / "data" / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        scores: dict[str, float] = {}
        for name, fn in transforms.items():
            total = 0.0
            for rec in records:
                data = dict(rec["context"])
                data["prompt_text"] = fn(data["prompt_text"])
                ctx = RequestContext.from_dict(data)
                chosen = router.route(ctx)
                total += evaluator.score_request(ctx, rec["ground_truth"], chosen)["score"]
            scores[name] = total / len(records)

        orig = scores["original"]
        for name, score in scores.items():
            drop = orig - score
            assert drop <= 0.01, (
                f"[{split}] Layout '{name}' dropped avg_score by {drop:.4f} "
                f"(orig={orig:.4f}, variant={score:.4f})"
            )
