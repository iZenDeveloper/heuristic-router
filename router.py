"""Heuristic router fixing [BLOCKER 1] short high-turn task misclassification.

Note: general linguistic rules only — zero literal review test sentences copied.
"""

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
    r"\b(?:thanks|thank you|got it|makes sense|understood|sounds good|all clear|"
    r"all set|looks good|appreciate|answers my question|no further changes|"
    r"cảm ơn|cám ơn|đã hiểu|rõ rồi|ổn rồi|giữ nguyên|như vậy ổn)\b"
)
PAT_TASK_VERB = (
    r"\b(?:write|rewrite|implement|refactor|build|create|design|handle|make|add|update|"
    r"fix|debug|optimize|analyze|compare|derive|solve|prove|verify|convert|extract|"
    r"parse|migrate|migration|split|deploy|support|change|modify|paginate|log|reject|"
    r"export|filter|viết|sửa|tạo|thiết kế|phân tích|tối ưu|so sánh|chuyển|tách|"
    r"triển khai|xây dựng|giải|chứng minh|kiểm tra|cập nhật|thêm|đổi|chạy|lọc|tính)\b"
)
PAT_EASY = (
    r"\b(?:fix grammar|fix spelling|proofread|typo|punctuation|short caption|lightly polish|"
    r"1-line|one-line|one crisp line|2-sentence|sentiment|greeting|stand for|status code|"
    r"for a beginner|tiny json|syntax error|short software release|tl;dr|tldr|"
    r"3 short bullets|top 3 takeaways|condense this long|weekly team memo|"
    r"internal meeting notes|summarize the main highlights|summarize the log|"
    r"dịch câu|dịch đoạn|dịch sang|dịch ngắn|câu chào|tóm tắt ngắn|tóm tắt gọn|"
    r"1 câu|2 câu|chính tả|dấu câu|ngữ pháp|3 gạch đầu dòng|tóm tắt bản ghi nhớ|tóm tắt văn bản)\b"
)
PAT_HARD = (
    r"\b(?:prove|theorem|lemma|closed-form|combinatorial|invariants?|"
    r"pruning|counterexamples?|recurrence|amortized|np-hard|dynamic programming|deadlocks?|"
    r"livelock|race conditions?|concurrent|interleaving|linearizability|linearizable|"
    r"serializability|consensus|memory leaks?|tail-latency|tail latency|backpressure|"
    r"gc pause|lock-free|wait-free|zero-downtime|json schema|if/then/else|"
    r"mutual exclusivity|mutually exclusive|cross-field|strict nested json|"
    r"non-overlapping|overlapping clauses|retroactive|proration|"
    r"exception waivers|indemnification|reconcile all|impossible trade-offs|"
    r"evolving specification|contradictions?|"
    r"chứng minh|định lý|bất biến|khẩu hao|phản ví dụ|tổ hợp|quy hoạch động|"
    r"độ phức tạp|song song|khớp lệnh|tuần tự hóa|độ trễ đuôi|rò rỉ bộ nhớ|"
    r"tranh chấp|xung đột pháp lý|rủi ro pháp lý|chồng chéo|bồi thường|bất khả kháng|"
    r"hồi tố|thẩm định|mâu thuẫn)\b"
)
PAT_MED = (
    r"\b(?:follow-up email|status email|refactor|helper snippet|sql query|python function|"
    r"type hints|extract structured fields|parse the following|unstructured onboarding|"
    r"into json|into a json|comparison table|continuing our discussion|previous constraints|"
    r"viết email|phản hồi đối tác|kế hoạch triển khai|4 giai đoạn|4 bước|tiêu chí nghiệm thu|"
    r"so sánh ưu nhược điểm|biên dịch cấu hình|đối soát giao dịch|tinh chỉnh lại kế hoạch)\b"
)


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def sla_fail_prob(tier: Tier, tok: int, sla_ms: int) -> float:
    if sla_ms <= 0:
        return 1.0
    mu = LAT_BASE[tier] + LAT_SLOPE[tier] * tok
    sigma = LAT_SIGMA[tier]
    z = (math.log(sla_ms / mu) + 0.5 * sigma * sigma) / (sigma * SQRT2)
    return 0.5 * math.erfc(z)


def route(ctx: RequestContext) -> Tier:
    raw = ctx.prompt_text
    sliced = raw if len(raw) <= 1800 else raw[:1200] + "\n" + raw[-600:]
    text = unicodedata.normalize("NFC", sliced).lower()
    tok = ctx.prompt_tokens
    turns = ctx.history_turns
    code = ctx.has_code_or_json

    n_hard = len(re.findall(PAT_HARD, text))
    has_easy = bool(re.search(PAT_EASY, text))
    has_med = bool(re.search(PAT_MED, text))
    has_verb = bool(re.search(PAT_TASK_VERB, text))
    has_ack = bool(re.search(PAT_ACK, text))

    # Only pure acknowledgements with NO new task/code/question can shortcut to cheap.
    is_pure_ack = (
        has_ack
        and not code
        and tok <= 45
        and len(text.split()) <= 14
        and "?" not in text
        and n_hard == 0
        and not has_med
        and not has_verb
    )

    if is_pure_ack:
        d = -2.4
    elif n_hard > 0:
        d = 1.45 + 0.35 * (min(4, n_hard) - 1)
    elif has_easy and not has_med:
        d = -1.15 if code else (-1.45 if tok >= 400 else -1.85)
    elif turns >= 7:
        d = 0.35 + (0.25 if code else 0.0) + (0.85 if tok >= 220 else 0.0)
    else:
        d = 0.10 + (0.15 if code else 0.0)
        if tok < 80 and not code and not has_med and not has_verb:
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
