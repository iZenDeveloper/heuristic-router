"""Invariant tests documenting intentional router properties (outside locked checksums)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import router
from schema import RequestContext


def test_user_tier_invariance_on_dev_and_edge_cases() -> None:
    """Confirm free and paid users receive identical routing under identical difficulty/SLA/errors."""
    dev_path = ROOT / "data" / "dev.jsonl"
    checked = 0
    with dev_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            data = json.loads(line)["context"]
            ctx_free = RequestContext.from_dict({**data, "user_tier": "free"})
            ctx_paid = RequestContext.from_dict({**data, "user_tier": "paid"})
            assert router.route(ctx_free) == router.route(ctx_paid)
            checked += 1
    assert checked == 500
