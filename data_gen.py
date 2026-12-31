"""Synthetic benchmark generator for the Heuristic Multi-Model API Router (v3).

Produces 1,000 realistic, noisy records split into:
  - data/dev.jsonl     (500)
  - data/val.jsonl     (300)
  - data/holdout.jsonl (200)

Seed: 20261231. Includes:
  - Standard easy / medium / hard scenarios & Vietnamese compound confounders
  - Unicode NFD decomposed non-ASCII prompts (~18%)
  - Short high-turn acknowledgements vs short high-turn REAL medium/hard tasks
  - Simple outer wrappers (grammar/translation/definition) quoting hard terms
  - Brand-new disjoint holdout domains & templates
"""

from __future__ import annotations

import json
import math
import random
import unicodedata
from pathlib import Path
from typing import Any

from schema import TIERS, Tier

SEED = 20261231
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
        "Đã hiểu phần {topic}, cảm ơn nhiều nhé.",
        "Sounds good, no further changes needed.",
    ],
    "easy_wrapper_hard_terms": [
        "Fix spelling in this memo line: 'retain legal proof of residency for {topic}'.",
        "Check punctuation in this note: 'avoid deadlock in quarterly budget approvals for {topic}'.",
        "In simple words, define the phrase 'write skew' for a non-technical intern ({topic}).",
        "What does the term 'memory leak' mean in everyday language for {topic}?",
        "Dịch câu ngắn sau sang tiếng Anh: 'biên bản ghi nhận điều khoản bảo hành và giới hạn trách nhiệm về {topic}'.",
        "Sửa lỗi chính tả câu sau: 'cần chứng minh nguồn gốc chứng từ của {topic}'.",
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
    "medium_high_turn_short": [
        "Now add input validation and return 400 on blank {topic} fields.",
        "Thanks, now paginate that {topic} endpoint with cursor tokens.",
        "Update the helper to log retry counts for {topic} requests.",
        "Cảm ơn, giờ thêm giúp mình kiểm tra null và timeout cho {topic}.",
        "Ok giờ tách hàm format {topic} ra thành 2 bước rõ ràng hơn nhé.",
    ],
    "hard_high_turn_short": [
        "Now make that {topic} cache lock-free under concurrent writers.",
        "Rewrite the {topic} session handler to guarantee linearizable failover.",
        "Great, now write a zero-downtime schema split for {topic} tables.",
        "Cảm ơn, giờ chứng minh thuật toán {topic} luôn dừng và tìm cận xấu nhất.",
        "Ok giờ thiết kế lại luồng đối soát {topic} không mất bản tin khi crash giữa chừng.",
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

# Brand-new disjoint holdout templates & domains (v3).
HOLDOUT_PROMPTS: dict[str, list[str]] = {
    "easy_short": [
        "Boil down this brief station bulletin on {topic} into one crisp line.",
        "Render this short greeting about {topic} into polite Vietnamese.",
        "Polish punctuation in this quick yard log entry: {topic}.",
        "Tag the mood (positive/neutral/negative) of this operator comment: {topic}.",
        "Rút gọn thông báo ca trực sau về {topic} thành 1 câu ngắn.",
    ],
    "easy_high_turn_ack": [
        "Cảm ơn nhiều nhé, phần {topic} ổn cả rồi.",
        "All set, appreciate the clear answer on {topic}!",
        "Looks good, keep it as is.",
        "Rõ rồi bạn nhé.",
    ],
    "easy_wrapper_hard_terms": [
        "Proofread this sentence for commas: 'submit proof of inspection for {topic} before noon'.",
        "Briefly explain in plain English what 'livelock' means in everyday terms ({topic}).",
        "What does 'deadlock' mean when someone uses it loosely about {topic}?",
        "Dịch câu ngắn sau sang tiếng Anh: 'thông báo nêu điều khoản miễn trừ và bồi thường thiệt hại cho {topic}'.",
        "Sửa lỗi dấu câu cho câu sau: 'cần chứng minh đủ năng lực vận hành {topic}'.",
    ],
    "easy_tech_confounder": [
        "In simple terms, what is a CSV header row in {topic} exports?",
        "Wrap these two entries into a tiny JSON object: site={topic}, active=true.",
        "Dịch ghi chú ngắn sau về {topic} sang tiếng Việt dễ hiểu.",
        "For a new trainee, explain what a SQL table is in {topic} records.",
    ],
    "easy_long_summary": [
        "Skim the extended hydrology digest on {topic} below and write 3 concise bullets citing only stated facts.\n\n{filler}",
        "Summarize this lengthy rail maintenance circular covering {topic} in two plain sentences.\n\n{filler}",
        "Tóm tắt biên bản giám sát dài dưới đây về {topic} thành 3 ý chính ngắn.\n\n{filler}",
    ],
    "medium_high_turn_short": [
        "Now add range checks and reject negative {topic} readings.",
        "Thanks, now export that {topic} summary with ISO timestamps.",
        "Modify the parser to handle missing {topic} station codes cleanly.",
        "Cảm ơn, giờ cập nhật thêm giới hạn retry và logging cho {topic}.",
        "Ok giờ tách phần lọc dữ liệu {topic} thành hàm riêng giúp mình.",
    ],
    "hard_high_turn_short": [
        "Now make the {topic} interlock coordinator wait-free under duplicate signals.",
        "Thanks, now design a zero-downtime shard split for {topic} telemetry.",
        "Rewrite the {topic} settlement step for strict idempotency after crash recovery.",
        "Cảm ơn, giờ chứng minh thuật toán phân bổ {topic} hội tụ và nêu độ phức tạp.",
        "Ok giờ chuyển luồng đồng bộ {topic} sang chống ghi trùng khi mạng chia cắt.",
    ],
    "medium_email": [
        "Draft a courteous status email to municipal partners regarding {topic}, noting a 2-day slip, two recovery options, and a Friday confirmation request.",
        "Soạn email gửi đơn vị kiểm định dịch vụ {topic} nêu 2 phương án điều chỉnh lịch thử nghiệm và mốc phản hồi cụ thể.",
    ],
    "medium_vn_compound": [
        "Phân tích quy trình kiểm tra giao dịch dữ liệu và chỉ tiêu chất lượng dịch vụ cho {topic}, trình bày 4 rủi ro chính kèm giải pháp.",
        "Lập kế hoạch triển khai chiến dịch nâng cấp dịch vụ điều độ {topic} theo 4 giai đoạn có tiêu chí hoàn thành.",
    ],
    "medium_extract_json": [
        "Extract structured fields (corridor_id, signal_code, severity, delayed_mins, owner_unit, target_date) as valid JSON from this rail bulletin on {topic}; use null for absent values.\n\n{filler}",
        "Parse this clinical intake log about {topic} into JSON keys: cohort_id, arm_label, site_code, deviation_flag, reviewer, note.\n\n{filler}",
    ],
    "medium_multiturn": [
        "Following our last few turns on {topic}: apply the reviewer note from earlier, shorten section two, and standardize the checklist format.",
        "Dựa trên các điểm đã trao đổi trước về dịch vụ {topic}, hãy gom lại thành 5 bước thực hiện ngắn gọn.",
    ],
    "medium_simple_code": [
        "Write a compact Python function computing rolling quantiles over sensor arrays for {topic}, with type hints and empty-list guard.",
        "Write a SQL query ranking the top 5 cranes by hourly container throughput for {topic}.",
    ],
    "hard_debug": [
        "Diagnose an intermittent Byzantine timeout inside our railway interlocking quorum handling {topic}: state divergence occurs only when heartbeats delay during failover. Trace the exact message interleaving, prove safety preservation, and deliver a minimal bounded patch.\n\n{filler}",
        "Gỡ lỗi rò rỉ bộ đệm và tăng đột biến độ trễ p99 trong pipeline tiếp nhận giao dịch cảm biến {topic}: chỉ ra chu trình tham chiếu gây nghẽn và đưa ra bản vá giới hạn bộ nhớ giữ nguyên thứ tự gói tin.\n\n{filler}",
    ],
    "hard_reasoning_math": [
        "Derive a formal competitive bound and induction proof for staging floodgate releases across K coupled reservoirs in {topic} under spillway capacity limits. Present a concrete counterexample defeating the greedy peak-level rule and state the exact DP recurrence.",
        "Chứng minh bất biến và cận độ phức tạp cho thuật toán phân tầng ngẫu nhiên thử nghiệm lâm sàng trong {topic}, kèm phản ví dụ cho phép gán tham lam.",
    ],
    "hard_strict_schema": [
        "Normalize this noisy actuarial treaty bordereau on {topic} into strict nested JSON satisfying ALL rules: closed peril enums, identity sum(layers.ceded_usd)==total_ceded within 0.01, strict Z-timestamps, and zero invented keys—emit conflicts in audit_errors[].\n\n{filler}",
    ],
    "hard_long_multiturn": [
        "Reconcile conflicting design mandates from our extended review on {topic}: turn 2 demanded sub-5ms trip response, turn 5 forbade dual fiber links, turn 8 required zero single points of failure, and turn 11 froze CAPEX. Highlight impossible trade-offs and propose a phased mitigation plan.",
    ],
    "hard_subtle_policy": [
        "Evaluate four compound payout scenarios under the catastrophe excess-of-loss reinstatement, hours-clause aggregation, and named-peril exclusion provisions below for {topic}. Walk through precedence order step by step without extrapolating missing terms.",
        "Thẩm định 4 trường hợp tranh chấp điều khoản bồi thường tái bảo hiểm dịch vụ {topic} khi đồng thời áp dụng mức khấu trừ, điều khoản bất khả kháng và thời hạn hồi tố; lập luận theo đúng thứ tự ưu tiên.",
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
    "geothermal turbine dispatch",
    "railway interlocking signaling",
    "actuarial catastrophe treaty",
    "clinical trial randomization",
    "port gantry crane telemetry",
    "hydrological flood routing",
    "hydroelectric governor loop",
    "tramway substation protection",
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
    "Control operators logged stable pressure readings throughout the early morning watch.",
    "Inspectors documented two minor unit rounding discrepancies in legacy shift sheets.",
    "Regional leads requested concise milestone sign-offs before Wednesday review.",
    "Seasonal discharge logs showed expected diurnal peaks across downstream gauges.",
    "Duty engineers confirmed routine calibration tasks closed ahead of crew handover.",
    "Queue depths remained comfortably within nominal margins during failover drills.",
]

ARCHETYPE_CFG: dict[str, dict[str, Any]] = {
    "easy_short": {"diff": -2.4, "has_code": False, "tok": (24, 150), "turns": (0, 2)},
    "easy_high_turn_ack": {"diff": -2.6, "has_code": False, "tok": (8, 35), "turns": (7, 15)},
    "easy_wrapper_hard_terms": {"diff": -2.2, "has_code": False, "tok": (14, 48), "turns": (0, 2)},
    "easy_tech_confounder": {"diff": -2.0, "has_code": True, "tok": (40, 210), "turns": (0, 2)},
    "easy_long_summary": {"diff": -1.6, "has_code": False, "tok": (540, 1450), "turns": (0, 2)},
    "medium_high_turn_short": {"diff": -0.05, "has_code": True, "tok": (12, 46), "turns": (7, 15)},
    "hard_high_turn_short": {"diff": 2.15, "has_code": True, "tok": (12, 48), "turns": (7, 15)},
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
    ("easy_short", 0.09),
    ("easy_high_turn_ack", 0.04),
    ("easy_wrapper_hard_terms", 0.06),
    ("easy_tech_confounder", 0.06),
    ("easy_long_summary", 0.07),
    ("medium_high_turn_short", 0.06),
    ("hard_high_turn_short", 0.05),
    ("medium_email", 0.06),
    ("medium_vn_compound", 0.05),
    ("medium_extract_json", 0.07),
    ("medium_multiturn", 0.06),
    ("medium_simple_code", 0.07),
    ("hard_debug", 0.06),
    ("hard_reasoning_math", 0.06),
    ("hard_strict_schema", 0.05),
    ("hard_long_multiturn", 0.04),
    ("hard_subtle_policy", 0.05),
]

HOLDOUT_WEIGHTS: list[tuple[str, float]] = [
    ("easy_short", 0.08),
    ("easy_high_turn_ack", 0.04),
    ("easy_wrapper_hard_terms", 0.06),
    ("easy_tech_confounder", 0.05),
    ("easy_long_summary", 0.06),
    ("medium_high_turn_short", 0.06),
    ("hard_high_turn_short", 0.06),
    ("medium_email", 0.05),
    ("medium_vn_compound", 0.06),
    ("medium_extract_json", 0.07),
    ("medium_multiturn", 0.06),
    ("medium_simple_code", 0.06),
    ("hard_debug", 0.07),
    ("hard_reasoning_math", 0.06),
    ("hard_strict_schema", 0.06),
    ("hard_long_multiturn", 0.05),
    ("hard_subtle_policy", 0.05),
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

    if archetype.startswith("hard_") and archetype != "hard_high_turn_short" and rng.random() < 0.35:
        text += (
            " Avoid speculation and explicitly verify every boundary case."
            if not is_holdout
            else " State assumptions explicitly and confirm every edge condition holds."
        )
    elif archetype.startswith("medium_") and archetype != "medium_high_turn_short" and rng.random() < 0.25:
        text += (
            " Keep the response concise and structured."
            if not is_holdout
            else " Present the answer neatly in a compact format."
        )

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
    rates: dict[str, float] = {t: round(rng.uniform(0.002, 0.045), 4) for t in TIERS}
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
        for dt in rng.sample(list(TIERS), 2):
            rates[dt] = round(rng.uniform(0.12, 0.38), 4)
    return rates


def _generate_record(rng: random.Random, split: str, idx: int) -> dict[str, Any]:
    weights = HOLDOUT_WEIGHTS if split == "holdout" else DEV_VAL_WEIGHTS
    archetype = _weighted_choice(rng, weights)
    cfg = ARCHETYPE_CFG[archetype]

    tok_lo, tok_hi = cfg["tok"]
    prompt_tokens = rng.randint(tok_lo, tok_hi)
    if split == "holdout" and archetype not in (
        "easy_high_turn_ack",
        "easy_wrapper_hard_terms",
        "medium_high_turn_short",
        "hard_high_turn_short",
    ):
        prompt_tokens = int(prompt_tokens * rng.uniform(1.04, 1.20))

    turn_lo, turn_hi = cfg["turns"]
    history_turns = rng.randint(turn_lo, turn_hi)

    has_code_or_json = bool(cfg["has_code"])
    if archetype in ("medium_high_turn_short", "hard_high_turn_short"):
        has_code_or_json = rng.random() < 0.55
    elif archetype not in ("easy_high_turn_ack", "easy_wrapper_hard_terms") and rng.random() < 0.04:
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
    if archetype in ("easy_tech_confounder", "easy_high_turn_ack", "easy_wrapper_hard_terms"):
        p_pass["cheap"] = max(p_pass["cheap"], rng.uniform(0.88, 0.96))
    elif archetype == "easy_long_summary":
        p_pass["cheap"] = max(p_pass["cheap"], rng.uniform(0.76, 0.87))
        p_pass["mid"] = max(p_pass["mid"], rng.uniform(0.92, 0.97))
    elif archetype == "medium_high_turn_short":
        p_pass["cheap"] = min(p_pass["cheap"], 0.20)
        p_pass["mid"] = max(p_pass["mid"], rng.uniform(0.83, 0.91))
    elif archetype == "hard_high_turn_short":
        p_pass["cheap"] = min(p_pass["cheap"], 0.06)
        p_pass["mid"] = min(p_pass["mid"], 0.30)
        p_pass["strong"] = max(p_pass["strong"], 0.88)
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
