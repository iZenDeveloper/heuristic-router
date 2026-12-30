"""Synthetic benchmark generator for the Heuristic Multi-Model API Router (v2).

Produces 1,000 realistic, noisy records split into:
  - data/dev.jsonl     (500)
  - data/val.jsonl     (300)
  - data/holdout.jsonl (200)

Includes realistic confounders (tech terms in simple Q&A, long summaries,
Vietnamese compound nouns containing 'dịch', English 'improve'/'approve',
Unicode NFD decomposed strings, high-turn short acknowledgements) and an
uncontaminated holdout split with disjoint domains and phrasing templates.
"""

from __future__ import annotations

import json
import math
import random
import unicodedata
from pathlib import Path
from typing import Any

from schema import TIERS, Tier

SEED = 20261230
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

SPLIT_COUNTS: dict[str, int] = {
    "dev": 500,
    "val": 300,
    "holdout": 200,
}

DEV_VAL_PROMPTS: dict[str, list[str]] = {
    "easy_short": [
        "Summarize this 2-sentence product update into one crisp line: {topic}.",
        "Translate the following greeting into polite Vietnamese: {topic}.",
        "Fix grammar and punctuation in this quick Slack note: {topic}.",
        "Classify the sentiment (positive/neutral/negative) of this review: {topic}.",
        "Improve this short caption for an internal announcement about {topic}.",
        "Approve or lightly polish this 1-line status update on {topic}.",
        "Tóm tắt ngắn thông báo sau trong 1 câu dễ hiểu: {topic}.",
        "Dịch câu chào ngắn sau sang tiếng Anh tự nhiên: {topic}.",
    ],
    "easy_high_turn_ack": [
        "Cảm ơn bạn nhé, giải thích về {topic} vậy là rõ rồi!",
        "Ok thanks, that answers my question on {topic}!",
        "Tuyệt vời, giữ nguyên bản nháp {topic} này giúp mình nhé.",
        "Got it — please improve just the title casing on {topic} in one line.",
        "Đã hiểu phần {topic}, cảm ơn nhiều nhé.",
    ],
    "easy_tech_confounder": [
        "In simple terms, what does HTTP status code 404 mean when checking {topic}?",
        "Format these two fields as a tiny JSON object: name={topic}, status=active.",
        "Translate this short software release note about {topic} into Vietnamese.",
        "Explain the difference between a list and a tuple in Python for a beginner ({topic}).",
        "What does SQL stand for, and when do teams mention it in {topic} reports?",
        "Is this a syntax error? Check this one-line snippet: print('{topic}').",
    ],
    "easy_long_summary": [
        "Below is a pasted weekly team memo about {topic}. Please summarize the main highlights in 3 short bullets without adding new facts.\n\n{filler}",
        "Read the internal meeting notes on {topic} below and list just the top 3 takeaways in plain text.\n\n{filler}",
        "Condense this long newsletter article covering {topic} into a friendly 2-sentence TL;DR for busy readers.\n\n{filler}",
        "Hãy tóm tắt bản ghi nhớ nội bộ dài dưới đây về {topic} thành 3 gạch đầu dòng ngắn gọn.\n\n{filler}",
    ],
    "medium_email": [
        "Draft a polite yet firm follow-up email to a client regarding {topic}, acknowledging their delay while proposing two concrete next steps and a Thursday deadline.",
        "Write an executive status email about {topic} tailored for non-technical leadership: highlight progress, one risk, and the specific decision needed.",
        "Viết email phản hồi đối tác về hợp đồng dịch vụ {topic}, giọng điệu chuyên nghiệp, đề xuất 2 phương án xử lý kèm mốc thời gian rõ ràng.",
    ],
    "medium_vn_compound": [
        "Phân tích quy trình đối soát giao dịch và cam kết chất lượng dịch vụ cho {topic}, nêu 4 rủi ro vận hành thường gặp và hướng khắc phục thực tế.",
        "Đề xuất kế hoạch triển khai chiến dịch chuyển đổi dịch vụ {topic} theo 4 giai đoạn kèm tiêu chí nghiệm thu rõ ràng.",
        "So sánh ưu nhược điểm của hai phương án biên dịch cấu hình và kiểm thử dịch vụ nội bộ cho {topic}.",
    ],
    "medium_extract_json": [
        "Extract structured fields (customer_name, order_id, issue_category, priority, requested_action, due_date) as valid JSON from this support ticket about {topic}. Use null if missing.\n\n{filler}",
        "Parse the following vendor note about {topic} into a JSON object with keys vendor, amount_usd, currency, renewal_term, owner, and summary.\n\n{filler}",
        "Convert this unstructured onboarding message on {topic} into JSON matching keys: team, region, launch_window, blocker, contact.\n\n{filler}",
    ],
    "medium_multiturn": [
        "Continuing our discussion on {topic}: incorporate the feedback from turn 2, shorten the second section, and keep the examples realistic.",
        "Based on the previous constraints we agreed on for {topic}, revise the comparison table to include maintenance effort and migration risk.",
        "Dựa trên các ý đã trao đổi ở các lượt trước về dịch vụ {topic}, hãy tinh chỉnh lại kế hoạch thành 4 bước cụ thể.",
    ],
    "medium_simple_code": [
        "Write a clean Python function to group a list of dicts by a key and count occurrences for {topic}, including a brief docstring and type hints.",
        "Write a SQL query joining orders and customers to find top 5 regions by monthly spend for {topic}.",
        "Refactor this small helper snippet for {topic} to remove duplicate conditionals and handle empty input safely.",
    ],
    "hard_debug": [
        "Investigate this intermittent concurrency deadlock in our async worker pool handling {topic}: tasks stall only under burst load after retry backoff. Identify the root cause, prove the race interleaving step by step, and supply a minimal lock-free fix without breaking idempotency.\n\n{filler}",
        "Analyze this memory leak and tail-latency spike in a streaming parser for {topic}. Correlate the reference cycle, backpressure queue growth, and GC pause behavior, then propose a bounded-memory patch preserving ordering guarantees.\n\n{filler}",
        "Thiết kế và gỡ lỗi race condition trong hệ thống khớp lệnh giao dịch {topic} ở tải 50k TPS: chỉ ra chuỗi interleaving gây lệch số dư và đề xuất cơ chế khóa/phi khóa đảm bảo tuần tự hóa nghiêm ngặt.\n\n{filler}",
    ],
    "hard_reasoning_math": [
        "Derive a closed-form bound and prove correctness for scheduling jobs with precedence constraints and cooldown windows in {topic}. Verify your proof on a counterexample where a greedy earliest-deadline heuristic fails, and show the DP recurrence with complexity.",
        "Solve this multi-step combinatorial optimization problem for {topic}: partition N weighted items into K capacity-bounded bins with pairwise incompatibility edges, prove the pruning invariant, and outline exact vs approximation trade-offs.",
        "Chứng minh tính đúng đắn của bất biến vòng lặp và độ phức tạp khẩu hao cho thuật toán định tuyến giao dịch thời gian thực trong {topic}, kèm phản ví dụ cho chiến lược tham lam.",
    ],
    "hard_strict_schema": [
        "Transform the messy audit excerpt below about {topic} into strict nested JSON adhering to ALL rules: (1) exact enum values only, (2) cross-field check sum(line_items)==total_usd within 0.01, (3) ISO-8601 UTC timestamps, (4) zero hallucinated fields—emit explicit validation_errors array for every conflict.\n\n{filler}",
        "Generate a strict JSON Schema AND a validated instance payload for {topic} enforcing conditional if/then/else dependencies, regex formats, mutual exclusivity between legacy_id and v2_uuid, and non-overlapping effective date intervals.\n\n{filler}",
    ],
    "hard_long_multiturn": [
        "Reconcile all requirements from our extended thread on {topic}: turn 2 mandated zero downtime, turn 5 capped infra spend, turn 8 added multi-region failover, and turn 10 rejected eventual consistency. Produce a coherent architecture decision record highlighting impossible trade-offs and a phased rollout.",
        "Audit the evolving specification across our conversation about {topic}. List every contradiction introduced since the early turns, resolve each with justification, and produce the final unambiguous technical plan.",
    ],
    "hard_subtle_policy": [
        "Review the overlapping reimbursement clauses below for {topic}. Determine eligibility across four edge cases where regional caps, retroactive cancellations, partial-period proration, and exception waivers interact simultaneously. Justify each ruling step by step citing exact clause conditions without guessing unstated terms.",
        "Thẩm định 4 tình huống xung đột pháp lý chồng chéo trong hợp đồng dịch vụ đám mây về {topic}, nơi giới hạn bồi thường, điều khoản bất khả kháng và thời gian hồi tố cùng kích hoạt; lập luận chặt chẽ từng bước theo đúng điều kiện hợp đồng.",
    ],
}

# Completely disjoint holdout templates & domains (unseen by Phase 2 solver).
HOLDOUT_PROMPTS: dict[str, list[str]] = {
    "easy_short": [
        "Write a 1-sentence digest of this brief ground-station note on {topic}.",
        "Convert this short crew greeting regarding {topic} into natural Vietnamese.",
        "Clean up typos and commas in this quick dispatch memo: {topic}.",
        "Improve the phrasing of this one-line dashboard label for {topic}.",
        "Tóm gọn thông báo vận hành sau về {topic} trong đúng một câu dễ đọc.",
    ],
    "easy_high_turn_ack": [
        "Cảm ơn nhé, phương án cho {topic} như vậy ổn rồi!",
        "Thanks, everything on {topic} makes sense now.",
        "Approve this 1-line tag label for {topic} as written.",
        "Rõ rồi nhé, không cần chỉnh thêm phần {topic} đâu.",
    ],
    "easy_tech_confounder": [
        "In plain language, what is a JSON payload used for in {topic} logs?",
        "Represent these two attributes as a minimal JSON snippet: unit={topic}, healthy=true.",
        "Dịch câu ghi chú kỹ thuật ngắn sau về {topic} sang tiếng Việt tự nhiên.",
        "For a newcomer, state the basic role of a Python script in {topic} reporting.",
    ],
    "easy_long_summary": [
        "Scan the lengthy shift log on {topic} below and output 3 short bullet points capturing only stated facts.\n\n{filler}",
        "Summarize this extended maintenance bulletin for {topic} in two plain sentences.\n\n{filler}",
        "Tóm tắt biên bản giao ca dài dưới đây về {topic} thành 3 ý ngắn gọn, không suy diễn thêm.\n\n{filler}",
    ],
    "medium_email": [
        "Compose a measured stakeholder email concerning {topic}: note the schedule slip, list two mitigation options, and request sign-off before Wednesday.",
        "Soạn thư trao đổi với nhà cung cấp dịch vụ {topic} về tiến độ nghiệm thu, nêu rõ 2 đề xuất điều chỉnh lịch và đầu mối phụ trách.",
    ],
    "medium_vn_compound": [
        "Xây dựng quy trình giám sát giao dịch điện năng và đánh giá chất lượng dịch vụ trạm biến áp cho {topic}, trình bày 4 chỉ số cốt lõi.",
        "Lập khung kế hoạch vận hành chiến dịch bảo dưỡng dịch vụ kỹ thuật cho {topic} gồm 4 bước và điều kiện hoàn tất.",
    ],
    "medium_extract_json": [
        "Extract keys (vessel_id, port_code, demurrage_days, status_flag, owner_team, target_eta) as valid JSON from this maritime notice on {topic}; set unknown fields to null.\n\n{filler}",
        "Convert the unstructured fab incident note below about {topic} into a JSON object containing wafer_lot, tool_bay, defect_ppm, hold_reason, engineer, action.\n\n{filler}",
    ],
    "medium_multiturn": [
        "Building on our last few turns covering {topic}: fold in the safety margin change, tighten paragraph two, and align the rollout steps.",
        "Tổng hợp các điểm đã thống nhất ở những lượt trao đổi trước về dịch vụ {topic} thành danh sách kiểm tra 5 mục có người phụ trách.",
    ],
    "medium_simple_code": [
        "Implement a concise Python function computing moving median over fixed windows for {topic} readings, complete with type hints and edge-case check.",
        "Write an ANSI SQL query aggregating top 5 substation feeders by peak load imbalance for {topic}.",
    ],
    "hard_debug": [
        "Root-cause a rare livelock in our consensus replication ring for {topic} triggered when leader lease renewal races asymmetric packet drop. Trace the exact message schedule violating progress, prove safety preservation, and provide a minimal deterministic patch.\n\n{filler}",
        "Gỡ lỗi hiện tượng nghẽn đuôi p99 và rò rỉ bộ nhớ trong bộ định tuyến giao dịch viễn thám {topic} dưới tải đột biến: chứng minh nguyên nhân từ vòng tham chiếu bất đồng bộ và đề xuất bản vá giới hạn bộ nhớ vẫn giữ thứ tự bản tin.\n\n{filler}",
    ],
    "hard_reasoning_math": [
        "Establish a tight upper bound and formal induction proof for allocating spinning-reserve capacity across N coupled microgrids in {topic} under N-1 contingency constraints. Give an explicit counterexample breaking myopic marginal dispatch and derive the exact dynamic program.",
        "Chứng minh chặt chẽ cận trên sai số và độ phức tạp thời gian của thuật toán cân bằng tải giao dịch lưới điện cho {topic}, đồng thời xây dựng phản ví dụ bác bỏ quy tắc ưu tiên cục bộ.",
    ],
    "hard_strict_schema": [
        "Convert the raw charterparty settlement extract on {topic} below into strict nested JSON obeying every constraint: closed status enums, arithmetic identity sum(legs.freight_usd)==net_total within 0.01, normalized Z-timestamps, and zero fabricated keys—collect all anomalies under schema_conflicts[].\n\n{filler}",
    ],
    "hard_long_multiturn": [
        "Integrate every architectural mandate across our multi-turn design review for {topic}: turn 2 fixed sub-10ms failover, turn 4 forbade cross-zone egress fees, turn 7 demanded strict serializability, and turn 9 froze hardware headcount. Expose mutually incompatible goals and propose a staged compromise.",
    ],
    "hard_subtle_policy": [
        "Adjudicate four compound claim scenarios under the maritime laytime, weather-working-day exclusion, and demurrage cap provisions below for {topic}. Trace how notice-of-readiness offsets, partial tidal delays, and signed addenda interact step by step without assuming unstated facts.",
        "Phân tích 4 tình huống tranh chấp hợp đồng dịch vụ vận tải biển về {topic} khi điều khoản phạt chậm tàu, miễn trừ thời tiết xấu và phụ lục giới hạn bồi thường cùng phát sinh; giải trình từng bước theo đúng thứ tự ưu tiên điều khoản.",
    ],
}

DEV_VAL_TOPICS = [
    "invoice reconciliation",
    "checkout webhook retries",
    "onboarding portal",
    "quarterly ARR dashboard",
    "customer feedback queue",
    "inventory sync platform",
    "search ranking cache",
    "API rate limiter",
    "mobile push gateway",
    "partner billing ledger",
]

HOLDOUT_TOPICS = [
    "orbital telemetry downlink",
    "wafer lithography yield",
    "grid frequency droop control",
    "bulk carrier laytime audit",
    "subsea cable transponder monitoring",
    "avionic bus redundancy",
    "LNG terminalregasification schedule",
    "photomask defect classification",
]

FILLER_SENTENCES_DEV = [
    "Operations noted steady throughput across regional hubs during Tuesday morning checks.",
    "The team flagged minor formatting inconsistencies in three incoming partner notes.",
    "Stakeholders requested clear milestones prior to the next monthly review meeting.",
    "Historical snapshots indicate moderate seasonal variation over the past two quarters.",
    "Support leads confirmed no major customer escalation remained open after noon.",
    "Observed latency remained well inside baseline envelopes during routine batch runs.",
]

FILLER_SENTENCES_HOLDOUT = [
    "Watch engineers recorded nominal signal margins throughout the nocturnal pass window.",
    "Quality inspectors noted two timestamp rounding differences in archived lot summaries.",
    "Sector coordinators requested concise readiness sign-offs ahead of Monday calibration.",
    "Quarterly telemetry baselines reflected predictable diurnal load cycles at coastal nodes.",
    "Shift supervisors verified routine maintenance tickets closed prior to crew rotation.",
    "Buffer occupancy stayed well below warning thresholds during scheduled transfer tests.",
]

ARCHETYPE_CFG: dict[str, dict[str, Any]] = {
    "easy_short": {"diff": -2.4, "has_code": False, "tok": (24, 150), "turns": (0, 2)},
    "easy_high_turn_ack": {"diff": -2.6, "has_code": False, "tok": (10, 55), "turns": (7, 15)},
    "easy_tech_confounder": {"diff": -2.0, "has_code": True, "tok": (40, 210), "turns": (0, 2)},
    "easy_long_summary": {"diff": -1.6, "has_code": False, "tok": (540, 1450), "turns": (0, 2)},
    "medium_email": {"diff": -0.3, "has_code": False, "tok": (115, 380), "turns": (0, 3)},
    "medium_vn_compound": {"diff": -0.1, "has_code": False, "tok": (140, 420), "turns": (0, 4)},
    "medium_extract_json": {"diff": -0.15, "has_code": True, "tok": (180, 620), "turns": (0, 3)},
    "medium_multiturn": {"diff": 0.0, "has_code": False, "tok": (140, 460), "turns": (3, 6)},
    "medium_simple_code": {"diff": 0.05, "has_code": True, "tok": (120, 450), "turns": (0, 4)},
    "hard_debug": {"diff": 2.1, "has_code": True, "tok": (320, 1250), "turns": (1, 8)},
    "hard_reasoning_math": {"diff": 2.3, "has_code": False, "tok": (210, 690), "turns": (0, 5)},
    "hard_strict_schema": {"diff": 2.15, "has_code": True, "tok": (280, 950), "turns": (1, 6)},
    "hard_long_multiturn": {"diff": 2.05, "has_code": False, "tok": (360, 1150), "turns": (7, 16)},
    "hard_subtle_policy": {"diff": 2.15, "has_code": False, "tok": (190, 540), "turns": (0, 4)},
}

DEV_VAL_WEIGHTS: list[tuple[str, float]] = [
    ("easy_short", 0.11),
    ("easy_high_turn_ack", 0.05),
    ("easy_tech_confounder", 0.08),
    ("easy_long_summary", 0.08),
    ("medium_email", 0.07),
    ("medium_vn_compound", 0.06),
    ("medium_extract_json", 0.08),
    ("medium_multiturn", 0.07),
    ("medium_simple_code", 0.08),
    ("hard_debug", 0.08),
    ("hard_reasoning_math", 0.07),
    ("hard_strict_schema", 0.06),
    ("hard_long_multiturn", 0.05),
    ("hard_subtle_policy", 0.06),
]

HOLDOUT_WEIGHTS: list[tuple[str, float]] = [
    ("easy_short", 0.09),
    ("easy_high_turn_ack", 0.05),
    ("easy_tech_confounder", 0.07),
    ("easy_long_summary", 0.07),
    ("medium_email", 0.06),
    ("medium_vn_compound", 0.07),
    ("medium_extract_json", 0.08),
    ("medium_multiturn", 0.07),
    ("medium_simple_code", 0.07),
    ("hard_debug", 0.09),
    ("hard_reasoning_math", 0.08),
    ("hard_strict_schema", 0.07),
    ("hard_long_multiturn", 0.06),
    ("hard_subtle_policy", 0.07),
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

    if archetype.startswith("hard_") and rng.random() < 0.35:
        text += (
            " Avoid speculation and explicitly verify every boundary case."
            if not is_holdout
            else " State assumptions explicitly and confirm every edge condition holds."
        )
    elif archetype.startswith("medium_") and rng.random() < 0.25:
        text += (
            " Keep the response concise and structured."
            if not is_holdout
            else " Present the answer neatly in a compact format."
        )

    # Emit ~18% of non-ASCII prompts in Unicode NFD to test normalization resilience.
    if any(ord(ch) > 127 for ch in text) and rng.random() < 0.18:
        text = unicodedata.normalize("NFD", text)
    return text


def _sample_sla(rng: random.Random, user_tier: str, split: str) -> int:
    is_holdout = split == "holdout"
    u = rng.random()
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
        t = rng.choice(TIERS)
        rates[t] = round(rng.uniform(0.065, 0.098), 4)
    elif u < 0.185:
        weights = (
            [("cheap", 0.30), ("mid", 0.38), ("strong", 0.32)]
            if is_holdout
            else [("cheap", 0.28), ("mid", 0.36), ("strong", 0.36)]
        )
        out_tier = _weighted_choice(rng, weights)
        rates[out_tier] = round(rng.uniform(0.115, 0.42), 4)
    elif u < 0.20:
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
    if split == "holdout" and archetype != "easy_high_turn_ack":
        prompt_tokens = int(prompt_tokens * rng.uniform(1.04, 1.20))

    turn_lo, turn_hi = cfg["turns"]
    history_turns = rng.randint(turn_lo, turn_hi)

    has_code_or_json = bool(cfg["has_code"])
    if rng.random() < 0.04 and archetype != "easy_high_turn_ack":
        has_code_or_json = not has_code_or_json

    if archetype.startswith("hard_"):
        p_paid = 0.68
    elif archetype.startswith("medium_"):
        p_paid = 0.50
    else:
        p_paid = 0.34
    user_tier = "paid" if rng.random() < p_paid else "free"

    sla_max_ms = _sample_sla(rng, user_tier, split)
    current_error_rate = _sample_error_rates(rng, split)
    prompt_text = _sample_prompt_text(rng, archetype, prompt_tokens, split)

    turn_factor = 0.0
    if archetype != "easy_high_turn_ack":
        if history_turns >= 7:
            turn_factor = 0.45 + 0.04 * min(history_turns - 7, 9)
        elif history_turns >= 3:
            turn_factor = 0.22

    tok_factor = (
        0.08 * (prompt_tokens / 1000.0)
        if archetype == "easy_long_summary"
        else 0.16 * max(0.0, (prompt_tokens - 300) / 1000.0)
    )
    strict_code_bonus = 0.20 if archetype in ("hard_debug", "hard_strict_schema") else 0.0
    noise = rng.gauss(0.0, 0.44)
    latent = float(cfg["diff"]) + turn_factor + tok_factor + strict_code_bonus + noise

    p_pass: dict[Tier, float] = {
        "cheap": _sigmoid(-1.85 * (latent - (-1.05))),
        "mid": _sigmoid(-1.75 * (latent - 0.95)),
        "strong": _sigmoid(-1.55 * (latent - 3.35)),
    }

    if prompt_tokens > 900 and archetype != "easy_long_summary":
        p_pass["cheap"] *= 0.80
        p_pass["mid"] *= 0.92
    if archetype in ("easy_tech_confounder", "easy_high_turn_ack"):
        p_pass["cheap"] = max(p_pass["cheap"], rng.uniform(0.88, 0.96))
    elif archetype == "easy_long_summary":
        p_pass["cheap"] = max(p_pass["cheap"], rng.uniform(0.76, 0.87))
        p_pass["mid"] = max(p_pass["mid"], rng.uniform(0.92, 0.97))
    elif archetype == "hard_subtle_policy":
        p_pass["cheap"] = min(p_pass["cheap"], 0.10)
        p_pass["mid"] = min(p_pass["mid"], 0.34)
        p_pass["strong"] = max(p_pass["strong"], 0.87)

    quality: dict[Tier, float] = {}
    for tier in TIERS:
        q = 1.0 if rng.random() < p_pass[tier] else 0.0
        if rng.random() < 0.05:
            q = 1.0 - q
        quality[tier] = q

    est_out_tokens = max(
        35,
        int(
            rng.uniform(65, 175)
            + (220 if archetype.startswith("hard_") else 90 if archetype.startswith("medium_") else 18)
            + 0.08 * prompt_tokens
        ),
    )
    cost_usd: dict[Tier, float] = {
        "cheap": round((prompt_tokens * 0.10 + est_out_tokens * 0.30) / 1_000_000, 7),
        "mid": round((prompt_tokens * 0.70 + est_out_tokens * 2.10) / 1_000_000, 7),
        "strong": round((prompt_tokens * 3.20 + est_out_tokens * 9.60) / 1_000_000, 7),
    }

    def _sample_latency(base: float, slope: float, sigma: float) -> int:
        mu = base + slope * prompt_tokens
        mult = math.exp(rng.gauss(0.0, sigma))
        return max(120, int(round(mu * mult)))

    latency_ms: dict[Tier, int] = {
        "cheap": _sample_latency(195.0, 0.042, 0.16),
        "mid": _sample_latency(540.0, 0.105, 0.17),
        "strong": _sample_latency(1390.0, 0.230, 0.18),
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

    print(f"Generated synthetic dataset in {output_dir.name}/ (seed={seed}):")
    for split, n in counts.items():
        print(f"  - {split}.jsonl: {n} records")
    print("Dev summary (val/holdout details intentionally suppressed):")
    print(f"  - Difficulty buckets: {dev_archetypes}")
    print(f"  - Dev outage records (any tier > 0.1): {dev_outages}/{counts['dev']}")
    print(f"  - Dev moderate/tight SLA (<= 2200ms): {dev_tight_sla}/{counts['dev']}")


if __name__ == "__main__":
    generate_all()
