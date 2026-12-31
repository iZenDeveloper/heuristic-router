"""Empirical-Bayes shrinkage + tail-safe log-normal EU router (v3).

Design note ([MINOR 6]): `ctx.user_tier` ("free" | "paid") is intentionally
ignored because the benchmark objective weights quality (1.0) and normalized
cost (-0.3) identically across user plans. Omitting it prevents plan-tier
shortcut overfitting and keeps routing consistent for free and paid requests;
in production with tier-specific budgets, pass `lambda_cost[ctx.user_tier]`
into the utility term.
"""

import math
import re
import unicodedata
from schema import RequestContext, TIERS, Tier

_ERR_LIMIT = 0.1
_NORM_COST: dict[Tier, float] = {"cheap": 0.03125, "mid": 0.21875, "strong": 1.0}
_LAT_BASE: dict[Tier, float] = {"cheap": 198.2, "mid": 553.3, "strong": 1439.5}
_LAT_SLOPE: dict[Tier, float] = {"cheap": 0.0407, "mid": 0.0937, "strong": 0.1606}
# Slightly widened sigma (x1.08) hedges against tail SLA breach asymmetry (-2.0 penalty).
_LAT_SIGMA: dict[Tier, float] = {"cheap": 0.172, "mid": 0.190, "strong": 0.183}
_SQRT2 = math.sqrt(2.0)

# Beta(1,1)-smoothed quality matrix strictly from data/dev.jsonl counts.
_Q_EASY = (0.873, 0.976, 0.928)
_Q_MED = (0.197, 0.736, 0.921)
_Q_HARD = (0.043, 0.074, 0.753)

_WRAP_RE = (
    r"^(?:please\s+|can you\s+|hãy\s+)?(?:(?:fix|check|correct|polish|improve|approve|proofread|edit|"
    r"sửa(?:\s+lỗi)?|kiểm\s+tra).{0,45}\b(?:grammar|spelling|punctuation|typo|caption|status|chính\s+tả|"
    r"ngữ\s+pháp|dấu\s+câu)\b|translate\b.{0,85}\b(?:into|to)\b|dịch\b.{0,75}\bsang\b|"
    r"in\s+(?:simple|plain|everyday)\s+(?:terms|words)\b|what\s+does\b.{0,70}\b(?:mean|stand\s+for)\b|"
    r"define\s+(?:the\s+)?(?:term|phrase)\b|explain\s+(?:the\s+difference|like\b|in\s+simple)|"
    r"is\s+this\s+a\s+syntax\s+error\b|classify\s+the\s+sentiment\b|format\s+these\s+two\s+fields\b|"
    r"(?:summarize|condense)\b.{0,75}\b(?:into|in|tl;?dr|bullet|sentence)\b|tóm\s+tắt\b.{0,65}"
    r"\b(?:ngắn|trong\s+\d+\s+câu|bản\s+ghi\s+nhớ|ý\s+chính)\b|(?:read|review)\b.{0,105}"
    r"\blist\s+(?:just\s+|only\s+)?(?:the\s+)?top\s+\d+\b|below\s+is\s+a\s+pasted\b.{0,75}\b(?:memo|notes|article|log)\b)"
)

_ACK_CORE_RE = (
    r"(?:\b(?:thanks?|thank\s+you|got\s+it|sounds\s+good|all\s+good|all\s+set|looks\s+good|"
    r"makes\s+sense|all\s+clear|understood|noted|perfect|great|awesome|ok(?:ay|ie|e)?|"
    r"cheers|appreciate\s+it|no\s+further\s+changes|keep\s+it\s+as\s+is|works\s+for\s+me)\b|"
    r"(?:cảm\s+ơn|cám\s+ơn|đã\s+hiểu|hiểu\s+rồi|rõ\s+rồi|ổn\s+(?:cả\s+)?rồi|được\s+rồi|tuyệt\s+vời))"
)
_ACK_STRIP_RE = (
    r"(?:\b(?:thank\s+you(?:\s+(?:very|so)\s+much)?|thanks?(?:\s+(?:a\s+lot|so\s+much|again))?|"
    r"got\s+it|sounds\s+good|all\s+good|all\s+set|looks\s+good|makes\s+sense(?:\s+now)?|all\s+clear|"
    r"no\s+further\s+changes(?:\s+needed)?|keep\s+it\s+as\s+is|appreciate\s+it|works\s+for\s+me|"
    r"ok(?:ay|ie|e)?|yep|yup|yes|sure|great|perfect|awesome|nice|cool|understood|noted|clear|cheers)\b|"
    r"(?:cảm\s+ơn(?:\s+(?:bạn|anh|chị|em|mọi\s+người))?(?:\s+rất)?(?:\s+nhiều)?|"
    r"cám\s+ơn(?:\s+(?:bạn|anh|chị|em))?(?:\s+nhiều)?|đã\s+hiểu|hiểu\s+rồi|rõ\s+rồi|ổn(?:\s+cả)?\s+rồi|"
    r"được\s+rồi|tuyệt\s+vời|như\s+vậy(?:\s+là)?\s+(?:rõ|ổn|được)(?:\s+rồi)?|vậy(?:\s+là)?\s+(?:rõ|ổn|được)(?:\s+rồi)?|"
    r"không\s+cần(?:\s+(?:chỉnh|sửa))?\s+thêm(?:\s+đâu)?|giữ\s+nguyên(?:\s+như\s+vậy)?|"
    r"(?:bạn|anh|chị|em|mình|nhé|nha|nhỉ|nhá|nhe|ạ|ơi|luôn|nhiều|rất|rồi|đâu|vậy|vâng|dạ)))"
)


def _is_pure_ack(text: str) -> bool:
    if not re.search(_ACK_CORE_RE, text):
        return False
    return re.sub(r"[\s.,!~;:…—–\-]+", "", re.sub(_ACK_STRIP_RE, " ", text)) == ""

_HARD_RE = (
    r"(?:\b(?:prove|closed[- ]form|combinatorial|optimization\s+problem|invariant|counterexample|"
    r"recurrence|amortized|linearizab\w*|lock[- ]free|wait[- ]free|zero[- ]downtime|"
    r"multi[- ]region|failover|deadlock|livelock|race\s+condition|memory\s+leak|tail[- ]latency|"
    r"gc\s+pause|backpressure|interleaving|concurrent|strict\s+(?:json|nested\s+json)|"
    r"json\s+schema|cross[- ]field|mutual\s+exclusivity|boundary\s+case|"
    r"overlapping\b.{0,28}\bclauses|retroactive|contradictions?|reconcile\s+all|"
    r"architecture|theorem|np[- ]hard|formal\s+proof)\b|"
    r"(?:chứng\s+minh|bất\s+biến|phản\s+ví\s+dụ|khẩu\s+hao|tuần\s+tự\s+hóa|"
    r"phi\s+khóa|gỡ\s+lỗi|xung\s+đột\s+pháp\s+lý|thẩm\s+định|chồng\s+chéo|"
    r"bất\s+khả\s+kháng|hồi\s+tố|kiến\s+trúc))"
)

_MED_RE = (
    r"(?:\b(?:draft|write)\b.{0,45}\b(?:email|letter|proposal|status|executive|follow[- ]up)\b|"
    r"\b(?:extract|parse|convert)\b.{0,55}\b(?:json|fields?|keys?|structured|yaml|csv)\b|"
    r"\b(?:python\s+function|sql\s+query|refactor|helper\s+snippet|type\s+hints|docstring|paginate|"
    r"input\s+validation|return\s+400|log\s+retry|update\s+the\s+helper|add\s+validation|"
    r"continuing\s+our|based\s+on\s+the\s+previous|agreed\s+on|revise\s+the|now\s+add|now\s+paginate|"
    r"endpoint|script|unit\s+test|migration\s+risk)\b|(?:viết\s+email|phản\s+hồi\s+đối\s+tác|"
    r"giao\s+dịch|dịch\s+vụ|biên\s+dịch|đối\s+soát|phân\s+tích|so\s+sánh|ưu\s+nhược\s+điểm|"
    r"đề\s+xuất\s+kế\s+hoạch|triển\s+khai|tiêu\s+chí\s+nghiệm\s+thu|rủi\s+ro\s+vận\s+hành|"
    r"cam\s+kết\s+chất\s+lượng|quy\s+trình|dựa\s+trên\s+các\s+ý|tách\s+hàm|kiểm\s+tra\s+đầu\s+vào|giờ\s+thêm|giờ\s+tách))"
)


def _p_breach(tier: Tier, tok: int, sla_ms: int) -> float:
    if sla_ms <= 0:
        return 1.0
    mu = _LAT_BASE[tier] + _LAT_SLOPE[tier] * tok
    sigma = _LAT_SIGMA[tier]
    z = (math.log(sla_ms / mu) + 0.5 * sigma * sigma) / (sigma * _SQRT2)
    return 0.5 * math.erfc(z)


def _posteriors(text: str, tok: int, turns: int, code: bool, is_wrap: bool) -> tuple[float, float, float]:
    lead = re.split(r"[:'\"“‘]", text[:180], maxsplit=1)[0]
    if is_wrap and turns <= 2 and not re.search(_HARD_RE, lead):
        return (0.95, 0.05, 0.0)
    n_hard = min(3, len(re.findall(_HARD_RE, text)))
    n_med = min(3, len(re.findall(_MED_RE, text)))
    s_easy = 0.8 if (tok < 180 and turns <= 2) else (0.7 if (tok >= 550 and turns <= 2 and not code) else -0.3)
    s_med = 0.7 if (120 <= tok < 550 or (3 <= turns <= 6) or (turns >= 7 and tok < 60 and n_hard == 0)) else 0.0
    s_hard = 0.6 if ((turns >= 7 and (tok >= 60 or code)) or (tok >= 250 and code)) else (-0.9 if (turns >= 7 and tok < 60 and n_hard == 0 and not code) else (-0.4 if tok < 150 and turns <= 2 else 0.1))
    s_hard += 2.6 * n_hard
    s_med += 1.9 * n_med - 0.5 * n_hard
    s_easy -= (2.6 if n_hard > 0 else 0.0) + (1.8 if n_med > 0 else 0.0)
    mx = max(s_easy, s_med, s_hard)
    ex = (math.exp(s_easy - mx), math.exp(s_med - mx), math.exp(s_hard - mx))
    z = ex[0] + ex[1] + ex[2]
    return (ex[0] / z, ex[1] / z, ex[2] / z)


def route(ctx: RequestContext) -> Tier:
    raw = ctx.prompt_text
    tok = ctx.prompt_tokens
    turns = ctx.history_turns
    code = ctx.has_code_or_json
    sla = ctx.sla_max_ms
    rates = ctx.current_error_rate

    clipped = raw if len(raw) <= 1800 else raw[:1200] + "\n" + raw[-600:]
    text = unicodedata.normalize("NFC", clipped).lower().strip()
    is_wrap = bool(re.search(_WRAP_RE, text[:180]))
    is_ack = (
        not code and tok <= 45 and len(raw) <= 220 and "?" not in text and _is_pure_ack(text)
    )
    if is_ack and rates.get("cheap", 1.0) <= _ERR_LIMIT and _p_breach("cheap", tok, sla) < 0.25:
        return "cheap"

    pe, pm, ph = _posteriors(text, tok, turns, code, is_wrap)
    q_hats = (
        pe * _Q_EASY[0] + pm * _Q_MED[0] + ph * _Q_HARD[0],
        pe * _Q_EASY[1] + pm * _Q_MED[1] + ph * _Q_HARD[1],
        pe * _Q_EASY[2] + pm * _Q_MED[2] + ph * _Q_HARD[2],
    )
    best_tier: Tier = "mid"
    best_util = -1e9
    for idx, tier in enumerate(TIERS):
        err_pen = 3.0 if rates.get(tier, 1.0) > _ERR_LIMIT else 0.0
        util = q_hats[idx] - 0.3 * _NORM_COST[tier] - 2.0 * _p_breach(tier, tok, sla) - err_pen
        if util > best_util:
            best_util = util
            best_tier = tier
    return best_tier
