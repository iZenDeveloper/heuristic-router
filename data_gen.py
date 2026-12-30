"""Synthetic benchmark generator for the Heuristic Multi-Model API Router.

Produces 1,000 realistic, noisy records split into:
  - data/dev.jsonl     (500)
  - data/val.jsonl     (300)
  - data/holdout.jsonl (200)

Holdout uses a disjoint phrasing pool and a modest distribution shift to detect
overfitting and brittle keyword memorization.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

from schema import TIERS, Tier

SEED = 20260420
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

SPLIT_COUNTS: dict[str, int] = {
    "dev": 500,
    "val": 300,
    "holdout": 200,
}

# Disjoint text templates for dev/val vs holdout.
DEV_VAL_PROMPTS: dict[str, list[str]] = {
    "easy_short": [
        "Summarize this 2-sentence product update into one crisp line: {topic}.",
        "Translate the following greeting into polite Vietnamese: {topic}.",
        "Fix grammar and punctuation in this quick Slack note: {topic}.",
        "Classify the sentiment (positive/neutral/negative) of this review: {topic}.",
        "Give a plain-English one-paragraph explanation of {topic}.",
        "Tóm tắt ngắn thông báo sau trong 1 câu dễ hiểu: {topic}.",
        "Dịch câu ngắn sau sang tiếng Anh tự nhiên: {topic}.",
        "List 3 bullet takeaways from this brief customer FAQ: {topic}.",
    ],
    "easy_tech_confounder": [
        "In simple terms, what does HTTP status code 404 mean when debugging {topic}?",
        "Format these two fields as a tiny JSON object: name={topic}, status=active.",
        "Translate this short software release note about {topic} into Vietnamese.",
        "Explain the difference between a list and a tuple in Python for a beginner ({topic}).",
        "What does SQL stand for, and when do teams mention it in {topic} reports?",
        "Is this a syntax error? Check this one-line snippet: print('{topic}').",
        "Give a 1-line summary of the term 'algorithm' in the context of {topic}.",
        "Convert this single CSV row 'id,tag\\n7,{topic}' into JSON.",
    ],
    "easy_long_summary": [
        "Below is a pasted weekly team memo about {topic}. Please summarize the main highlights in 3 short bullets without adding new facts.\n\n{filler}",
        "Read the internal meeting notes on {topic} below and extract just the top 3 action headlines in plain text.\n\n{filler}",
        "Condense this long newsletter article covering {topic} into a friendly 2-sentence TL;DR for busy readers.\n\n{filler}",
        "Hãy tóm tắt bản ghi nhớ nội bộ dài dưới đây về {topic} thành 3 gạch đầu dòng ngắn gọn.\n\n{filler}",
    ],
    "medium_email": [
        "Draft a polite yet firm follow-up email to a client regarding {topic}, acknowledging their delay while proposing two concrete next steps and a Thursday deadline.",
        "Write an executive status email about {topic} tailored for non-technical leadership: highlight progress, one risk, and the specific decision needed.",
        "Compose a customer apology email for a billing hiccup involving {topic}, maintaining a calm tone, stating next steps, and avoiding over-promising.",
        "Viết email phản hồi đối tác về {topic}, giọng điệu chuyên nghiệp, đề xuất 2 phương án xử lý kèm mốc thời gian rõ ràng.",
    ],
    "medium_extract_json": [
        "Extract structured fields (customer_name, order_id, issue_category, priority, requested_action, due_date) as valid JSON from this support ticket about {topic}. Use null if missing.\n\n{filler}",
        "Parse the following vendor note about {topic} into a JSON object with keys vendor, amount_usd, currency, renewal_term, owner, and summary.\n\n{filler}",
        "Convert this unstructured onboarding message on {topic} into JSON matching keys: team, region, launch_window, blocker, contact.\n\n{filler}",
    ],
    "medium_multiturn": [
        "Continuing our discussion on {topic}: incorporate the feedback from turn 2, shorten the second section, and keep the examples realistic.",
        "Based on the previous constraints we agreed on for {topic}, revise the comparison table to include maintenance effort and migration risk.",
        "Tie together my last few questions about {topic} into one structured checklist with clear owners and acceptance criteria.",
        "Dựa trên các ý đã trao đổi ở các lượt trước về {topic}, hãy tinh chỉnh lại kế hoạch thành 4 bước cụ thể và ngắn gọn.",
    ],
    "medium_simple_code": [
        "Write a clean Python function to group a list of dicts by a key and count occurrences for {topic}, including a brief docstring and type hints.",
        "Write a SQL query joining orders and customers to find top 5 regions by monthly spend for {topic}.",
        "Refactor this small helper snippet for {topic} to remove duplicate conditionals and handle empty input safely.",
        "Create a minimal TypeScript interface and validation helper for a {topic} settings payload.",
    ],
    "hard_debug": [
        "Investigate this intermittent concurrency deadlock in our async worker pool handling {topic}: tasks stall only under burst load after retry backoff. Identify the root cause, prove the race interleaving step by step, and supply a minimal lock-free fix without breaking idempotency.\n\n{filler}",
        "Analyze this memory leak and tail-latency spike in a streaming parser for {topic}. Correlate the reference cycle, backpressure queue growth, and GC pause behavior, then propose a bounded-memory patch preserving ordering guarantees.\n\n{filler}",
        "Debug this subtle transaction isolation anomaly (write skew) in our {topic} service under repeatable read. Show the exact concurrent schedule that violates the invariant and provide a safe fix using constraints or locking.\n\n{filler}",
        "Phân tích lỗi race condition hiếm gặp khi đồng bộ cache phân tán cho {topic}: giải thích chuỗi interleaving gây stale read và đưa ra phương án sửa đảm bảo tuyến tính hóa.\n\n{filler}",
    ],
    "hard_reasoning_math": [
        "Derive a closed-form bound and prove correctness for scheduling jobs with precedence constraints and cooldown windows in {topic}. Verify your proof on a counterexample where a greedy earliest-deadline heuristic fails, and show the DP recurrence with complexity.",
        "Solve this multi-step combinatorial optimization problem for {topic}: partition N weighted items into K capacity-bounded bins with pairwise incompatibility edges, prove the pruning invariant, and outline exact vs approximation trade-offs.",
        "Given competing latency, throughput, and durability constraints for {topic}, compute the exact break-even arrival rate using queueing assumptions step by step, state every assumption explicitly, and test sensitivity if variance doubles.",
        "Chứng minh tính đúng đắn của bất biến vòng lặp và độ phức tạp amortized cho cấu trúc dữ liệu trượt theo cửa sổ thời gian trong bài toán {topic}, kèm phản ví dụ cho cách làm tham lam.",
    ],
    "hard_strict_schema": [
        "Transform the messy audit excerpt below about {topic} into strict nested JSON adhering to ALL rules: (1) exact enum values only, (2) cross-field check sum(line_items)==total_usd within 0.01, (3) ISO-8601 UTC timestamps, (4) zero hallucinated fields—emit explicit validation_errors array for every conflict.\n\n{filler}",
        "Generate a strict Draft-2020-12 JSON Schema AND a validated instance payload for {topic} enforcing conditional if/then/else dependencies, regex formats, mutual exclusivity between legacy_id and v2_uuid, and non-overlapping effective date intervals.\n\n{filler}",
    ],
    "hard_long_multiturn": [
        "Reconcile all requirements from our extended thread on {topic}: turn 2 mandated zero downtime, turn 5 capped infra spend, turn 8 added multi-region failover, and turn 10 rejected eventual consistency. Produce a coherent architecture decision record highlighting impossible trade-offs and a phased rollout.",
        "Audit the evolving specification across our conversation about {topic}. List every contradiction introduced since the early turns, resolve each with justification, and produce the final unambiguous technical plan.",
    ],
    "hard_subtle_policy": [
        "Review the overlapping reimbursement clauses below for {topic}. Determine eligibility across four edge cases where regional caps, retroactive cancellations, partial-period proration, and exception waivers interact simultaneously. Justify each ruling step by step citing exact clause conditions without guessing unstated terms.",
        "Compare the SLA credit formula, force-majeure carve-out, and scheduled-maintenance exclusion in this vendor agreement narrative about {topic}. Compute exact net liability across three simultaneous incident windows while verifying precedence rules and non-stacking caps.",
        "Đánh giá 4 tình huống ngoại lệ chồng chéo trong quy chế phê duyệt nội bộ về {topic}, nơi hạn mức theo cấp bậc, thời gian hồi tố và điều khoản miễn trừ cùng áp dụng; chỉ rõ điều kiện kích hoạt từng bước và không suy diễn thêm ngoài dữ liệu.",
    ],
}

HOLDOUT_PROMPTS: dict[str, list[str]] = {
    "easy_short": [
        "Give a concise 1-sentence takeaway of this brief dispatch about {topic}.",
        "Render this short operational notice on {topic} into clear Vietnamese.",
        "Tidy up spelling and comma placement in this quick handover note: {topic}.",
        "Tag the tone (upbeat/matter-of-fact/frustrated) of this feedback snippet: {topic}.",
        "Rút gọn bản tin nhanh sau về {topic} thành một câu trọng tâm.",
    ],
    "easy_tech_confounder": [
        "Briefly explain for a non-engineer what a JSON file is when sharing {topic} records.",
        "Put these two key-value pairs into a tiny JSON snippet: clinic={topic}, open=true.",
        "Translate the phrase 'retry after network timeout' in the context of {topic} to Vietnamese.",
        "In one paragraph, clarify why teams use Python scripts to clean {topic} spreadsheets.",
        "What does the acronym SQL refer to inside our {topic} dashboard notes?",
    ],
    "easy_long_summary": [
        "Skim this extended shift handover log concerning {topic} and return 3 brief bullet points covering only the stated facts.\n\n{filler}",
        "Distill the lengthy regional bulletin on {topic} below into a crisp two-sentence overview.\n\n{filler}",
        "Tổng hợp báo cáo ca trực dài dưới đây về {topic} thành đúng 3 ý chính ngắn.\n\n{filler}",
    ],
    "medium_email": [
        "Write a courteous escalation note to an external carrier regarding {topic}, summarizing the delay, asking for confirmation, and offering two delivery windows.",
        "Prepare a crisp leadership update email covering {topic}: milestone achieved, primary dependency, and requested sign-off by Friday.",
        "Soạn email thông báo thay đổi lịch bảo trì hệ thống {topic} gửi đối tác, nêu rõ ảnh hưởng tối thiểu và kênh hỗ trợ trực tiếp.",
    ],
    "medium_extract_json": [
        "Pull out fields (facility_code, shipment_ref, hazard_flag, severity, next_step, target_date) as clean JSON from this incident message about {topic}; leave missing values null.\n\n{filler}",
        "Map the unstructured intake note on {topic} below to JSON keys: ledger_id, counterparty, fee_bps, settlement_cycle, reviewer, note.\n\n{filler}",
    ],
    "medium_multiturn": [
        "Following up on our prior exchange around {topic}: apply the compliance edit we mentioned earlier, trim verbosity, and align the closing summary.",
        "Merge our last several adjustments on {topic} into one clean operational runbook checklist with assigned roles.",
    ],
    "medium_simple_code": [
        "Author a compact Python helper that deduplicates {topic} ledger records by composite key while preserving first-seen order, with type annotations.",
        "Draft a standard SQL aggregation returning the top 5 clinics by turnaround volume for {topic}.",
        "Simplify this short validation routine for {topic} so null and whitespace-only inputs return cleanly.",
    ],
    "hard_debug": [
        "Diagnose a subtle deadlock in our distributed settlement pipeline for {topic} occurring only when shard rebalancing overlaps idempotent retries. Reconstruct the exact execution interleaving, pinpoint the violated invariant, and design a minimal safe fix without sacrificing strict ordering.\n\n{filler}",
        "Track down an unbounded heap growth and p99 stall inside an incremental bytecode verifier for {topic}. Explain the retention path, queue coupling, and pause amplification, then write a bounded fix retaining deterministic output.\n\n{filler}",
        "Phân tích lỗi phantom read trong luồng đối soát sổ cái phân tán cho {topic} khi hai giao dịch chạy đồng thời; chỉ ra lịch thực thi gây sai số và đề xuất sửa an toàn tuyệt đối.\n\n{filler}",
    ],
    "hard_reasoning_math": [
        "Prove optimality or derive a tight competitive ratio for batching refrigerated route dispatches in {topic} under expiry deadlines and dock capacity limits. Construct an explicit counterexample defeating the greedy shortest-expiry strategy and give the exact DP transition.",
        "Perform a multi-step capacity and tail-latency derivation for multi-tenant ledger ingestion in {topic}. Specify every queueing assumption, compute the knee threshold symbolically, and verify sensitivity under heavy-tailed burst variance.",
        "Thiết lập chứng minh quy nạp và phân tích độ phức tạp cho thuật toán lập lịch tàu hàng có ràng buộc phụ thuộc chéo trong {topic}, đồng thời chỉ ra phản ví dụ cho heuristic tham lam.",
    ],
    "hard_strict_schema": [
        "Normalize this noisy regulatory filing snippet on {topic} into strict nested JSON satisfying ALL constraints: closed enum domains, reconciliation sum(entries.net)==batch_total within 0.01, UTC RFC-3339 dates, and zero invented attributes—record every discrepancy in conflicts[].\n\n{filler}",
        "Produce a Draft-2020-12 JSON Schema plus a conformant payload for {topic} healthcare routing enforcing conditional required branches, mutually exclusive legacy vs FHIR identifiers, pattern checks, and disjoint validity windows.\n\n{filler}",
    ],
    "hard_long_multiturn": [
        "Synthesize every constraint accumulated across our long architecture thread on {topic}: early turns required strict auditability, mid turns imposed tight regional residency, later turns added active-active failover under flat budget. Flag irreconcilable requirements and propose a staged design.",
        "Cross-check all design revisions across our extended conversation on {topic}. Enumerate conflicting commitments, explain resolution precedence, and publish a consistent rollout specification.",
    ],
    "hard_subtle_policy": [
        "Interpret the interacting indemnification, subrogation, and retro-period clauses below for {topic}. Resolve four compound edge cases where threshold deductibles, concurrent delays, and written waivers overlap. Provide step-by-step clause traceability without extrapolating missing facts.",
        "Evaluate the conflicting medical billing carve-outs, timely-filing exceptions, and coordination-of-benefits rules for {topic}. Determine exact payer liability across three overlapping claim windows while checking non-duplication precedence.",
        "Phân tích 4 tình huống ngoại lệ chồng lấn trong quy trình đối soát phí bảo hiểm về {topic} khi đồng thời có ngưỡng miễn trừ, hủy hồi tố và điều khoản ưu tiên; lập luận theo từng điều kiện mà không giả định thêm.",
    ],
}

DEV_VAL_TOPICS = [
    "invoice reconciliation",
    "checkout webhook retries",
    "onboarding portal",
    "quarterly ARR dashboard",
    "customer feedback queue",
    "inventory sync service",
    "search ranking cache",
    "API rate limiter",
    "mobile push notifications",
    "partner billing cycle",
    "support SLA tracker",
    "analytics ETL pipeline",
]

HOLDOUT_TOPICS = [
    "cold-chain freight dispatch",
    "FHIR claims intake",
    "clearinghouse ledger batch",
    "distributed compiler cache",
    "clinic triage scheduling",
    "customs manifest audit",
    "treasury FX settlement",
    "port berth allocation",
    "telemetry ingestion broker",
    "diagnostic lab routing",
]

FILLER_SENTENCES_DEV = [
    "Operations noted steady throughput across regional hubs during Tuesday morning checks.",
    "The team flagged minor formatting inconsistencies in three incoming partner notes.",
    "Stakeholders requested clear milestones prior to the next monthly review meeting.",
    "Historical snapshots indicate moderate seasonal variation over the past two quarters.",
    "Support leads confirmed no major customer escalation remained open after noon.",
    "A follow-up checklist was circulated so each owner could verify handover readiness.",
    "Observed latency remained well inside baseline envelopes during routine batch runs.",
    "Documentation links were updated to point reviewers toward the current reference sheet.",
]

FILLER_SENTENCES_HOLDOUT = [
    "Dispatch coordinators logged normal turnaround metrics throughout the overnight shift.",
    "Auditors highlighted two timestamp formatting quirks in legacy archive exports.",
    "Regional directors asked for concise checkpoints ahead of Friday compliance review.",
    "Baseline volume trends showed predictable weekday peaks across all active depots.",
    "Floor supervisors verified handover tickets were closed before morning rotation.",
    "Inspectors appended updated procedure references to the shared intake binder.",
    "Transfer queues remained balanced during scheduled maintenance verification windows.",
    "Record clerks reconciled duplicate reference tags prior to finalizing the digest.",
]

# Base archetype difficulty shifts and flags.
ARCHETYPE_CFG: dict[str, dict[str, Any]] = {
    "easy_short": {"diff": -2.4, "has_code": False, "tok": (28, 170), "turns": (0, 2)},
    "easy_tech_confounder": {"diff": -2.0, "has_code": True, "tok": (45, 220), "turns": (0, 2)},
    "easy_long_summary": {"diff": -1.55, "has_code": False, "tok": (520, 1450), "turns": (0, 2)},
    "medium_email": {"diff": -0.35, "has_code": False, "tok": (110, 380), "turns": (0, 3)},
    "medium_extract_json": {"diff": -0.15, "has_code": True, "tok": (180, 620), "turns": (0, 3)},
    "medium_multiturn": {"diff": 0.0, "has_code": False, "tok": (140, 480), "turns": (3, 6)},
    "medium_simple_code": {"diff": 0.05, "has_code": True, "tok": (120, 460), "turns": (0, 4)},
    "hard_debug": {"diff": 2.05, "has_code": True, "tok": (320, 1250), "turns": (1, 8)},
    "hard_reasoning_math": {"diff": 2.25, "has_code": False, "tok": (200, 680), "turns": (0, 5)},
    "hard_strict_schema": {"diff": 2.15, "has_code": True, "tok": (280, 950), "turns": (1, 6)},
    "hard_long_multiturn": {"diff": 2.0, "has_code": False, "tok": (360, 1150), "turns": (7, 16)},
    "hard_subtle_policy": {"diff": 2.1, "has_code": False, "tok": (190, 520), "turns": (0, 4)},
}

# Weight tables for dev/val vs holdout (slight distribution shift in holdout).
DEV_VAL_WEIGHTS: list[tuple[str, float]] = [
    ("easy_short", 0.13),
    ("easy_tech_confounder", 0.10),
    ("easy_long_summary", 0.09),
    ("medium_email", 0.09),
    ("medium_extract_json", 0.09),
    ("medium_multiturn", 0.09),
    ("medium_simple_code", 0.09),
    ("hard_debug", 0.08),
    ("hard_reasoning_math", 0.07),
    ("hard_strict_schema", 0.06),
    ("hard_long_multiturn", 0.05),
    ("hard_subtle_policy", 0.06),
]

HOLDOUT_WEIGHTS: list[tuple[str, float]] = [
    ("easy_short", 0.10),
    ("easy_tech_confounder", 0.09),
    ("easy_long_summary", 0.08),
    ("medium_email", 0.08),
    ("medium_extract_json", 0.09),
    ("medium_multiturn", 0.09),
    ("medium_simple_code", 0.09),
    ("hard_debug", 0.09),
    ("hard_reasoning_math", 0.08),
    ("hard_strict_schema", 0.07),
    ("hard_long_multiturn", 0.06),
    ("hard_subtle_policy", 0.08),
]


def _sigmoid(x: float) -> float:
    x = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def _weighted_choice(rng: random.Random, items: list[tuple[str, float]]) -> str:
    total = sum(w for _, w in items)
    r = rng.random() * total
    acc = 0.0
    for name, w in items:
        acc += w
        if r <= acc:
            return name
    return items[-1][0]


def _build_filler(rng: random.Random, pool: list[str], target_chars: int) -> str:
    if target_chars <= 0:
        return ""
    parts: list[str] = []
    cur = 0
    while cur < target_chars:
        s = rng.choice(pool)
        parts.append(s)
        cur += len(s) + 1
    return " ".join(parts)


def _sample_prompt_text(
    rng: random.Random,
    archetype: str,
    prompt_tokens: int,
    split: str,
) -> str:
    is_holdout = split == "holdout"
    templates = HOLDOUT_PROMPTS[archetype] if is_holdout else DEV_VAL_PROMPTS[archetype]
    topics = HOLDOUT_TOPICS if is_holdout else DEV_VAL_TOPICS
    fillers = FILLER_SENTENCES_HOLDOUT if is_holdout else FILLER_SENTENCES_DEV

    tpl = rng.choice(templates)
    topic = rng.choice(topics)
    approx_chars = max(0, int(prompt_tokens * 3.8) - 180)
    filler = _build_filler(rng, fillers, min(approx_chars, 2600)) if "{filler}" in tpl else ""
    text = tpl.format(topic=topic, filler=filler).strip()

    # Add realistic constraint suffixes occasionally without leaking archetype trivially.
    if archetype.startswith("hard_") and rng.random() < 0.35:
        extra = (
            " Avoid speculation and explicitly verify every boundary case."
            if not is_holdout
            else " State assumptions explicitly and confirm every edge condition holds."
        )
        text += extra
    elif archetype.startswith("medium_") and rng.random() < 0.25:
        extra = (
            " Keep the response concise and structured."
            if not is_holdout
            else " Present the answer neatly in a compact format."
        )
        text += extra
    elif archetype == "easy_short" and rng.random() < 0.20:
        extra = (
            " Keep it brief and avoid unnecessary detail."
            if not is_holdout
            else " Respond briefly in plain phrasing."
        )
        text += extra
    return text


def _sample_sla(rng: random.Random, user_tier: str, split: str) -> int:
    is_holdout = split == "holdout"
    u = rng.random()
    # Slight shift toward tighter SLAs for paid users and holdout.
    tight_cut = 0.16 if user_tier == "paid" else 0.12
    mod_cut = 0.38 if user_tier == "paid" else 0.30
    if is_holdout:
        tight_cut += 0.015
        mod_cut += 0.03
    if u < tight_cut:
        return rng.randint(480, 950)
    if u < mod_cut:
        return rng.randint(1150, 2200)
    return rng.randint(3500, 8000)


def _sample_error_rates(rng: random.Random, split: str) -> dict[str, float]:
    rates: dict[str, float] = {
        t: round(rng.uniform(0.002, 0.045), 4) for t in TIERS
    }
    u = rng.random()
    is_holdout = split == "holdout"
    if u < 0.06:
        # Borderline elevated, strictly <= 0.1 (should NOT trigger fallback penalty).
        t = rng.choice(TIERS)
        rates[t] = round(rng.uniform(0.065, 0.098), 4)
    elif u < 0.185:
        # Single-tier outage (> 0.1).
        weights = (
            [("cheap", 0.30), ("mid", 0.38), ("strong", 0.32)]
            if is_holdout
            else [("cheap", 0.28), ("mid", 0.36), ("strong", 0.36)]
        )
        out_tier = _weighted_choice(rng, weights)
        rates[out_tier] = round(rng.uniform(0.115, 0.42), 4)
    elif u < 0.20:
        # Dual-tier outage leaving one healthy tier.
        degraded = rng.sample(list(TIERS), 2)
        for dt in degraded:
            rates[dt] = round(rng.uniform(0.12, 0.38), 4)
    return rates


def _generate_record(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    weights = HOLDOUT_WEIGHTS if split == "holdout" else DEV_VAL_WEIGHTS
    archetype = _weighted_choice(rng, weights)
    cfg = ARCHETYPE_CFG[archetype]

    tok_lo, tok_hi = cfg["tok"]
    prompt_tokens = rng.randint(tok_lo, tok_hi)
    if split == "holdout":
        prompt_tokens = int(prompt_tokens * rng.uniform(1.04, 1.22))

    turn_lo, turn_hi = cfg["turns"]
    history_turns = rng.randint(turn_lo, turn_hi)

    # Occasional noisy flip on has_code_or_json flag (reflects imperfect detector).
    has_code_or_json = bool(cfg["has_code"])
    if rng.random() < 0.04:
        has_code_or_json = not has_code_or_json

    # Soft correlation between user_tier and task complexity.
    if archetype.startswith("hard_"):
        p_paid = 0.68
    elif archetype.startswith("medium_"):
        p_paid = 0.50
    else:
        p_paid = 0.32
    user_tier = "paid" if rng.random() < p_paid else "free"

    sla_max_ms = _sample_sla(rng, user_tier, split)
    current_error_rate = _sample_error_rates(rng, split)
    prompt_text = _sample_prompt_text(rng, archetype, prompt_tokens, split)

    # Continuous latent difficulty with realistic noise.
    turn_factor = 0.0
    if history_turns >= 7:
        turn_factor = 0.45 + 0.04 * min(history_turns - 7, 9)
    elif history_turns >= 3:
        turn_factor = 0.22

    # Mild length effect — high tokens hurt slightly unless it's an easy summary.
    tok_factor = 0.0
    if archetype == "easy_long_summary":
        tok_factor = 0.08 * (prompt_tokens / 1000.0)
    else:
        tok_factor = 0.16 * max(0.0, (prompt_tokens - 300) / 1000.0)

    strict_code_bonus = 0.20 if archetype in ("hard_debug", "hard_strict_schema") else 0.0
    noise = rng.gauss(0.0, 0.45)
    latent = float(cfg["diff"]) + turn_factor + tok_factor + strict_code_bonus + noise

    # Per-tier pass probabilities via calibrated logistic curves.
    p_pass: dict[Tier, float] = {
        "cheap": _sigmoid(-1.85 * (latent - (-1.05))),
        "mid": _sigmoid(-1.75 * (latent - 0.95)),
        "strong": _sigmoid(-1.55 * (latent - 3.35)),
    }

    # Slight extra difficulty for very long context on cheap, slight bonus on easy confounders.
    if prompt_tokens > 900 and archetype != "easy_long_summary":
        p_pass["cheap"] *= 0.80
        p_pass["mid"] *= 0.92
    if archetype == "easy_tech_confounder":
        p_pass["cheap"] = max(p_pass["cheap"], rng.uniform(0.84, 0.94))
    elif archetype == "easy_long_summary":
        p_pass["cheap"] = max(p_pass["cheap"], rng.uniform(0.74, 0.86))
        p_pass["mid"] = max(p_pass["mid"], rng.uniform(0.92, 0.97))
    elif archetype == "hard_subtle_policy":
        p_pass["cheap"] = min(p_pass["cheap"], 0.10)
        p_pass["mid"] = min(p_pass["mid"], 0.36)
        p_pass["strong"] = max(p_pass["strong"], 0.86)

    # Sample quality with ~6% stochastic label noise so perfection is impossible.
    quality: dict[Tier, float] = {}
    for tier in TIERS:
        q = 1.0 if rng.random() < p_pass[tier] else 0.0
        if rng.random() < 0.055:
            q = 1.0 - q
        quality[tier] = q

    # Realistic completion-token estimate & cost scaling (~1x : 7x : 32x).
    est_out_tokens = max(
        40,
        int(
            rng.uniform(70, 180)
            + (220 if archetype.startswith("hard_") else 90 if archetype.startswith("medium_") else 20)
            + 0.08 * prompt_tokens
        ),
    )
    cost_usd: dict[Tier, float] = {
        "cheap": round((prompt_tokens * 0.10 + est_out_tokens * 0.30) / 1_000_000, 7),
        "mid": round((prompt_tokens * 0.70 + est_out_tokens * 2.10) / 1_000_000, 7),
        "strong": round((prompt_tokens * 3.20 + est_out_tokens * 9.60) / 1_000_000, 7),
    }

    # Latency model (ms): base + token slope + positive jitter (occasional tail spike).
    def _sample_latency(base: float, slope: float, sigma: float) -> int:
        mu = base + slope * prompt_tokens
        mult = math.exp(rng.gauss(0.0, sigma))
        lat = int(round(mu * mult))
        return max(120, lat)

    latency_ms: dict[Tier, int] = {
        "cheap": _sample_latency(210.0, 0.045, 0.16),
        "mid": _sample_latency(560.0, 0.110, 0.17),
        "strong": _sample_latency(1450.0, 0.240, 0.18),
    }

    return {
        "id": f"{split}_{idx:04d}",
        "context": {
            "prompt_text": prompt_text,
            "prompt_tokens": prompt_tokens,
            "history_turns": history_turns,
            "has_code_or_json": has_code_or_json,
            "user_tier": user_tier,
            "sla_max_ms": sla_max_ms,
            "current_error_rate": current_error_rate,
        },
        "ground_truth": {
            tier: {
                "quality": quality[tier],
                "cost_usd": cost_usd[tier],
                "latency_ms": latency_ms[tier],
            }
            for tier in TIERS
        },
        "metadata": {
            "archetype": archetype,
            "split": split,
        },
    }


def generate_all(output_dir: Path = DATA_DIR, seed: int = SEED) -> None:
    """Generate dev, val, and holdout JSONL files with deterministic seeding."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    counts: dict[str, int] = {}
    dev_archetypes: dict[str, int] = {}
    dev_outages = 0
    dev_tight_sla = 0

    for split, count in SPLIT_COUNTS.items():
        records = [_generate_record(rng, split, i + 1) for i in range(count)]
        path = output_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        counts[split] = len(records)
        if split == "dev":
            for rec in records:
                arch = rec["metadata"]["archetype"]
                bucket = arch.split("_")[0]
                dev_archetypes[bucket] = dev_archetypes.get(bucket, 0) + 1
                if any(v > 0.1 for v in rec["context"]["current_error_rate"].values()):
                    dev_outages += 1
                if rec["context"]["sla_max_ms"] <= 2200:
                    dev_tight_sla += 1

    print(f"Generated synthetic dataset in {output_dir} (seed={seed}):")
    for split, n in counts.items():
        print(f"  - {split}.jsonl: {n} records")
    print(f"Dev summary (val/holdout details intentionally suppressed):")
    print(f"  - Difficulty buckets: {dev_archetypes}")
    print(f"  - Dev outage records (any tier > 0.1): {dev_outages}/{counts['dev']}")
    print(f"  - Dev moderate/tight SLA (<= 2200ms): {dev_tight_sla}/{counts['dev']}")


if __name__ == "__main__":
    generate_all()
