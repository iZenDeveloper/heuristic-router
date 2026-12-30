"""Round 2 Candidate C: Multi-match bilingual signal-density scorer with smooth logistic pass curves."""

from __future__ import annotations

import math
import re
import unicodedata

from schema import TIERS, RequestContext, Tier

NORM_COST: dict[Tier, float] = {"cheap": 0.03125, "mid": 0.21875, "strong": 1.0}
LAT_BASE: dict[Tier, float] = {"cheap": 198.0, "mid": 555.0, "strong": 1428.0}
LAT_SLOPE: dict[Tier, float] = {"cheap": 0.049, "mid": 0.098, "strong": 0.230}
LAT_SIGMA: dict[Tier, float] = {"cheap": 0.165, "mid": 0.172, "strong": 0.182}
SQRT2 = math.sqrt(2.0)

PAT_ACK = (
    r"\b(?:thanks|thank you|got it|makes sense|understood|sounds good|all clear|answers my question|"
    r"cảm ơn|cám ơn|đã hiểu|rõ rồi|giữ nguyên)\b"
)
PAT_EASY = (
    r"\b(?:fix grammar|typo|punctuation|short caption|lightly polish|1-line|one-line|one crisp line|"
    r"2-sentence|sentiment|greeting|stand for|status code|for a beginner|tiny json|syntax error|"
    r"short software release|tl;dr|tldr|3 short bullets|top 3 takeaways|condense this long|"
    r"weekly team memo|internal meeting notes|summarize the main highlights|summarize the log|"
    r"dịch câu|dịch đoạn|dịch sang|dịch ngắn|câu chào|tóm tắt ngắn|tóm tắt gọn|1 câu|2 câu|"
    r"chính tả|ngữ pháp|3 gạch đầu dòng|tóm tắt bản ghi nhớ|tóm tắt văn bản)\b"
)
PAT_HARD = (
    r"\b(?:prove|proof|theorem|lemma|closed-form|combinatorial|invariants?|pruning|counterexamples?|"
    r"recurrence|amortized|np-hard|dynamic programming|deadlocks?|race conditions?|interleaving|"
    r"linearizability|serializability|consensus|raft|paxos|memory leaks?|tail-latency|tail latency|"
    r"backpressure|gc pause|50k tps|lock-free|json schema|if/then/else|mutual exclusivity|"
    r"mutually exclusive|cross-field|strict nested json|adhering to all rules|non-overlapping|"
    r"overlapping reimbursement|overlapping clauses|retroactive|proration|exception waivers|"
    r"indemnification|reconcile all|impossible trade-offs|evolving specification|contradictions?|"
    r"verify every boundary case|without guessing unstated terms|"
    r"chứng minh|định lý|bất biến|khẩu hao|phản ví dụ|tổ hợp|quy hoạch động|độ phức tạp|song song|"
    r"khớp lệnh|tuần tự hóa|độ trễ đuôi|rò rỉ bộ nhớ|tranh chấp|xung đột pháp lý|rủi ro pháp lý|"
    r"chồng chéo|bồi thường|bất khả kháng|hồi tố|thẩm định|mâu thuẫn|lập luận chặt chẽ từng bước)\b"
)
PAT_MED = (
    r"\b(?:follow-up email|status email|refactor|helper snippet|sql query|python function|type hints|"
    r"extract structured fields|parse the following|unstructured onboarding|into json|into a json|"
    r"comparison table|continuing our discussion|previous constraints|"
    r"viết email|phản hồi đối tác|kế hoạch triển khai|4 giai đoạn|4 bước|tiêu chí nghiệm thu|"
    r"so sánh ưu nhược điểm|biên dịch cấu hình|đối soát giao dịch|tinh chỉnh lại kế hoạch)\b"
)


def sigmoid(x: float) -> float:
    """Numerically stable logistic function."""
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def sla_fail_prob(tier: Tier, tok: int, sla_ms: int) -> float:
    """Log-normal tail probability P(latency_ms > sla_max_ms)."""
    if sla_ms <= 0:
        return 1.0
    mu = LAT_BASE[tier] + LAT_SLOPE[tier] * tok
    sigma = LAT_SIGMA[tier]
    z = (math.log(sla_ms / mu) + 0.5 * sigma * sigma) / (sigma * SQRT2)
    return 0.5 * math.erfc(z)


def route(ctx: RequestContext) -> Tier:
    """Compute continuous task difficulty d and evaluate smooth logistic pass curves."""
    raw = ctx.prompt_text
    sliced = raw if len(raw) <= 1800 else raw[:1200] + "\n" + raw[-600:]
    text = unicodedata.normalize("NFC", sliced).lower()
    tok = ctx.prompt_tokens
    turns = ctx.history_turns
    code = ctx.has_code_or_json

    n_hard = min(4, len(re.findall(PAT_HARD, text)))
    has_easy = bool(re.search(PAT_EASY, text))
    has_ack = tok < 95 and (bool(re.search(PAT_ACK, text)) or (turns >= 7 and tok < 65))
    has_med = bool(re.search(PAT_MED, text))

    d = 0.0
    if has_ack:
        d = -2.4
    elif n_hard > 0:
        d = 1.45 + 0.35 * (n_hard - 1)
    elif has_easy and not has_med:
        d = -1.15 if code else (-1.45 if tok >= 400 else -1.85)
    else:
        d = 0.10 + (0.15 if code else 0.0) + (0.95 if (turns >= 7 and tok >= 220) else 0.0)
        if tok < 80 and not code and not has_med:
            d = -1.75

    probs: dict[Tier, float] = {
        "cheap": sigmoid(-1.15 - 2.10 * d),
        "mid": sigmoid(1.30 - 1.65 * d),
        "strong": sigmoid(2.65 - 1.05 * d),
    }

    rates = ctx.current_error_rate
    sla = ctx.sla_max_ms
    best_tier: Tier = "mid"
    best_util = -1e9
    for tier in TIERS:
        rate = rates.get(tier, 1.0)
        err_pen = 3.0 + 0.05 * rate if rate > 0.1 else 0.0
        util = probs[tier] - 0.3 * NORM_COST[tier] - 2.0 * sla_fail_prob(tier, tok, sla) - err_pen
        if util > best_util:
            best_util = util
            best_tier = tier
    return best_tier
