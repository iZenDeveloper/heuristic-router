"""Round 3C: Strongly-regularized (L2=2.5) hybrid logistic EU router.

Fitted solely on v4 data/dev.jsonl using refined instruction-only bilingual
indicators plus log-token length and WLS lognormal latency curves.
Intentionally ignores ctx.user_tier so free and paid users receive identical
routing under equal difficulty, SLA, and provider health.
"""

from __future__ import annotations

import math
import re
import unicodedata

from schema import TIERS, RequestContext, Tier

_ERR_LIMIT = 0.1
_COST: dict[Tier, float] = {"cheap": 0.03125, "mid": 0.21875, "strong": 1.0}
_LAT_A: dict[Tier, float] = {"cheap": 198.7, "mid": 555.0, "strong": 1406.5}
_LAT_B: dict[Tier, float] = {"cheap": 0.0429, "mid": 0.1015, "strong": 0.2284}
_LAT_S: dict[Tier, float] = {"cheap": 0.1591, "mid": 0.1669, "strong": 0.1811}
_WEIGHTS: dict[Tier, tuple[float, ...]] = {
    "cheap": (0.716, -2.477, -1.669, -1.809, 1.198, 1.354, 0.802, -0.655),
    "mid": (1.894, -3.333, -0.459, 0.226, 0.864, 0.631, 0.707, -0.410),
    "strong": (3.197, -1.119, 0.559, -0.147, 0.409, 0.234, 0.668, -0.561),
}
_SQRT2 = math.sqrt(2.0)
_ACK_CORE = (
    r"\b(?:thanks?|thank\s+you|thx|ty|got\s+it|understood|sounds?\s+good|looks?\s+good|"
    r"all\s+good|all\s+set|great|perfect|awesome|nice|cool|ok(?:ay|ie)?|lgtm|noted|"
    r"cảm\s+ơn|cám\s+ơn|tuyệt\s+vời|đã\s+hiểu|hiểu\s+rồi|ổn\s+rồi|rõ\s+rồi|được\s+rồi|chuẩn\s+rồi)\b"
)
_ACK_STRIP = (
    r"\b(?:thank\s+you(?:\s+(?:so|very)\s+much|\s+a\s+lot)?|thanks?(?:\s+a\s+lot|\s+again|\s+so\s+much)?|"
    r"no\s+(?:further|more)\s+(?:changes?|edits?|updates?)(?:\s+(?:needed|required))?|"
    r"nothing\s+(?:else|more)(?:\s+needed)?|that(?:'s|\s+is)\s+(?:all|it|great|perfect|fine|good|clear)|"
    r"keep\s+it(?:\s+as\s+is|\s+the\s+same)?|leave\s+it\s+as\s+is|sounds?\s+(?:good|great|fine)|"
    r"looks?\s+(?:good|great|right|clean)|all\s+(?:good|set|clear)|got\s+it|makes?\s+sense|"
    r"works?\s+for\s+me|good\s+to\s+go|không\s+cần\s+(?:sửa|thêm|chỉnh|thay\s+đổi)(?:\s+(?:gì|nữa))*|"
    r"giữ\s+nguyên|để\s+nguyên|đã\s+hiểu|hiểu\s+rồi|ổn\s+rồi|rõ\s+rồi|được\s+rồi|chuẩn\s+rồi|"
    r"xong\s+rồi|tuyệt\s+vời|rất\s+(?:tốt|ổn)|ok(?:ay|ie)?|great|perfect|awesome|nice|cool|cheers|"
    r"noted|lgtm|thx|ty|understood|fine|please|pls|again|much|very|so|yep|yup|yes|yeah|sure|"
    r"cảm|cám|ơn|bạn|mình|em|anh|chị|nhé|nha|nhỉ|ạ|ơi|nhiều|lắm|rồi|vậy|là|thế|ổn|rõ|tốt|tuyệt|ngon)\b"
)
_PUNCT_WS = r"[\s.,!;:…\-—'\"()\[\]/]+"
_WRAP_PAT = (
    r"^(?:please\s+|hãy\s+)?(?:fix\s+(?:the\s+)?(?:grammar|spelling|typos?|punctuation)|"
    r"check\s+(?:the\s+)?(?:grammar|spelling|punctuation)|proofread|polish|translate\b|define\b|"
    r"explain\s+(?:in\s+simple|the\s+difference\s+between)|in\s+simple\s+(?:terms|words)|"
    r"is\s+this\s+a\s+syntax\s+error|what\s+(?:is|are)\b|what\s+does\b.{1,55}\b(?:mean|stand\s+for)\b|"
    r"sửa\s+(?:lỗi\s+)?(?:chính\s+tả|ngữ\s+pháp|dấu\s+câu)|kiểm\s+tra\s+(?:chính\s+tả|ngữ\s+pháp|dấu\s+câu)|"
    r"dịch\s+(?:câu|đoạn|sang|ngắn|giúp|từ|nhanh|văn\s+bản)\b|định\s+nghĩa\s+ngắn|giải\s+thích\s+(?:ngắn|đơn\s+giản))"
    r"|\blà\s+gì\b|\blike\s+i(?:'|’)?m\s+(?:five|5|ten|10)\b|\beli5\b|\bfor\s+a\s+beginner\b"
)
_HARD_PATS: tuple[str, ...] = (
    r"\b(?:prove|proof|invariant\w*|theorem|lemma|closed-?form|amortized|worst-?case|terminat\w*|bound\w*|induction|asymptotic|big-?o|complexity|counterexample)\b|\b(?:chứng\s+minh|bất\s+biến|định\s+lý|khẩu\s+hao|hội\s+tụ|tính\s+đúng\s+đắn|độ\s+phức\s+tạp|quy\s+nạp|phản\s+chứng|cận\s+(?:trên|dưới))\b",
    r"\b(?:combinatorial|optimization|np-?(?:hard|complete)|knapsack|partition\w*|precedence\s+constraints?|dynamic\s+programming|recurrence|algorithm\w*|capacity-?bounded|minimax|shortest\s+path|convex|scheduling)\b|\b(?:tối\s+ưu\s+hóa|tổ\s+hợp|thuật\s+toán|quy\s+hoạch\s+động|lập\s+lịch|phân\s+hoạch)\b",
    r"\b(?:deadlock\w*|livelock\w*|race\s+condition\w*|lock-?free|wait-?free|linearizab\w*|serializab\w*|interleaving\w*|starvation|memory\s+barrier|happens-?before|mvcc|snapshot\s+isolation)\b|\b(?:khóa\s+chết|tương\s+tranh|đua\s+tranh|tuần\s+tự\s+hóa|lệch\s+số\s+dư)\b",
    r"\b(?:parallel\s+writes?|write\s+skew|phantom\s+read|lost\s+update\w*|write\s+contention|atomic(?:ally|ity)?|compare-?and-?swap|double-?spend|two-?phase|saga|outbox)\b|\b(?:xung\s+đột\s+ghi|ghi\s+song\s+song|ghi\s+đè)\b",
    r"\b(?:zero-?downtime|failover|split-?brain|consensus|raft|paxos|quorum|leader\s+election|exactly-?once|strong\s+consistency|blue-?green)\b|\b(?:không\s+downtime|chuyển\s+đổi\s+dự\s+phòng|đồng\s+thuận|nhất\s+quán)\b",
    r"\b(?:schema\s+migration\w*|data\s+migration\w*|zero-?downtime\s+migration|migration\s+script|rollback|backfill|crash\b|data\s+loss|idempoten\w*|back-?pressure|write-?ahead)\b|\b(?:không\s+mất\s+(?:bản\s+tin|dữ\s+liệu)|sự\s+cố\s+crash|bền\s+vững|mất\s+đồng\s+bộ)\b",
    r"\b(?:memory\s+leak\w*|tail-?latency|gc\s+pause\w*|reference\s+cycle\w*|oom|bounded-?memory|streaming\s+parser|intermittent|burst\s+load|heisenbug|flaky|p99|root\s+cause|stack\s+trace|flamegraph|retry\s+storm|circuit\s+breaker|thundering\s+herd|cascading)\b|\b(?:gỡ\s+lỗi|rò\s+rỉ\s+bộ\s+nhớ|độ\s+trễ\s+đuôi|nghẽn\s+cổ\s+chai|tràn\s+bộ\s+nhớ|treo\s+luồng|nguyên\s+nhân\s+gốc|đột\s+biến\s+độ\s+trễ)\b",
    r"\b(?:json\s+schema|json-?schema|strict\s+(?:nested\s+)?json|if/then/else|conditional\s+dependenc\w*|all\s+rules|exact\s+enum|cross-?field|oneof|anyof|allof|additionalproperties|contradict\w*|discrepanc\w*|inconsisten\w*|reconcil\w*\s+all|audit\s+the\s+evolving)\b|\b(?:lược\s+đồ\s+nghiêm\s+ngặt|điều\s+kiện\s+phụ\s+thuộc|mâu\s+thuẫn|đối\s+chiếu\s+toàn\s+bộ|ràng\s+buộc\s+chéo)\b",
    r"\b(?:overlapping|conflict\w*\s+clause\w*|edge\s+cases?|retroactiv\w*|eligibilit\w*|indemnif\w*|reimbursement\s+clauses?|force\s+majeure|carve-?out|precedence\s+rule|arbitration|ambigu\w*|loophole)\b|\b(?:xung\s+đột\s+pháp\s+lý|chồng\s+chéo|bất\s+khả\s+kháng|giới\s+hạn\s+bồi\s+thường|tình\s+huống\s+xung\s+đột|hồi\s+tố|ưu\s+tiên\s+áp\s+dụng)\b",
    r"\b(?:derive|guarantee|redesign|rewrite\b|re-?architect)\b|\b(?:thiết\s+kế\s+lại|viết\s+lại|đảm\s+bảo)\b",
)
_MED_PAT = (
    r"\b(?:email|follow-?up|executive|draft|extract|parse|convert|json|refactor|python\s+function|"
    r"sql\s+query|helper\s+snippet|paginate|validation|revis\w*|comparison|continuing|"
    r"previous\s+constraints|feedback\s+from\s+turn|migration\s+risk)\b|\b(?:viết\s+email|so\s+sánh|"
    r"đề\s+xuất\s+kế\s+hoạch|phân\s+tích\s+quy\s+trình|dựa\s+trên\s+các\s+ý|biên\s+dịch|giao\s+dịch|"
    r"dịch\s+vụ|chiến\s+dịch|kiểm\s+tra\s+null|tinh\s+chỉnh)\b"
)
_EASY_PAT = (
    r"\b(?:summarize|summary|condense|tl;?dr|bullet|takeaways?|highlights?|digest|memo|caption|"
    r"sentiment|classify|status\s+update|syntax\s+error|one-?line|release\s+note)\b|"
    r"\b(?:tóm\s+tắt|gạch\s+đầu\s+dòng|gợi\s+ý|phân\s+loại|bản\s+ghi\s+nhớ)\b"
)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def _is_pure_ack(text: str) -> bool:
    if not text or not re.search(_ACK_CORE, text):
        return False
    return re.sub(_PUNCT_WS, "", re.sub(_ACK_STRIP, " ", text)) == ""


def _extract_inst(clipped: str) -> tuple[str, bool]:
    paras = [p.strip() for p in re.split(r"\r?\n[ \t]*\r?\n|(?<=[:.?])\r?\n", clipped) if p.strip()]
    if not paras:
        return "", False
    cands = ([paras[-1]] + paras[1:4]) if len(paras[0]) > 600 else (paras[:4] + ([paras[-1]] if len(paras) > 4 else []))
    seen: set[str] = set()
    for p in cands:
        if len(p) <= 600 and p not in seen:
            seen.add(p)
            norm = unicodedata.normalize("NFC", p).lower()
            if re.search(_WRAP_PAT, norm) or re.search(_EASY_PAT, norm) or re.search(_MED_PAT, norm) or any(re.search(pat, norm) for pat in _HARD_PATS):
                return norm, len(paras) > 1
    fb = paras[-1] if (len(paras[0]) > 600 and len(paras[-1]) <= 600) else paras[0]
    return unicodedata.normalize("NFC", fb[:600]).lower(), len(paras) > 1


def route(ctx: RequestContext) -> Tier:
    """Maximize L2-regularized hybrid logistic expected utility."""
    raw, tok, turns, code = ctx.prompt_text, ctx.prompt_tokens, ctx.history_turns, ctx.has_code_or_json
    sla, rates = ctx.sla_max_ms, ctx.current_error_rate
    full_nfc = unicodedata.normalize("NFC", raw).lower() if len(raw) <= 220 else ""
    is_ack = not code and tok <= 45 and len(raw) <= 220 and "?" not in full_nfc and _is_pure_ack(full_nfc)
    if is_ack and rates.get("cheap", 1.0) <= _ERR_LIMIT and sla >= 100:
        return "cheap"

    clipped = raw if len(raw) <= 3200 else raw[:2000] + "\n\n" + raw[-1200:]
    text, has_body = _extract_inst(clipped)
    is_wrap = tok < 210 and bool(re.search(_WRAP_PAT, text)) and not is_ack
    is_short = tok < 60
    n_hard = 0 if is_ack else sum(1 for p in _HARD_PATS if re.search(p, text))
    if n_hard >= 2 and tok >= 60:
        is_wrap = False
    hard_hit = (not is_wrap) and (n_hard >= 2 if is_short else n_hard >= 1)
    has_easy = bool(re.search(_EASY_PAT, text))
    has_med = bool(re.search(_MED_PAT, text)) and not (is_wrap and not re.search(r"\bemail\b", text))

    is_hard = hard_hit or (turns >= 7 and tok >= 400 and not has_easy)
    is_med_ht = (not is_ack) and (not is_wrap) and (not is_hard) and turns >= 7 and tok < 60
    is_easy_long = (not is_ack) and (not is_wrap) and (not is_hard) and has_body and tok >= 450 and has_easy and not has_med
    is_med = (not is_ack) and (not is_wrap) and (not is_hard) and (not is_med_ht) and (not is_easy_long) and (
        has_med or (turns >= 3 and not has_easy) or (code and not has_easy and tok >= 100)
    )
    feats = (1.0, float(is_hard), float(is_med), float(is_med_ht), float(is_ack), float(is_wrap), float(is_easy_long), math.log1p(tok) / 7.0)

    best_tier: Tier = "mid"
    best_util = -1e9
    for tier in TIERS:
        q_hat = _sigmoid(sum(wi * xi for wi, xi in zip(_WEIGHTS[tier], feats)))
        mu = _LAT_A[tier] + _LAT_B[tier] * tok
        sigma = _LAT_S[tier]
        p_breach = 1.0 if sla <= 0 else 0.5 * math.erfc((math.log(sla / mu) + 0.5 * sigma * sigma) / (sigma * _SQRT2))
        err_pen = 3.0 if rates.get(tier, 1.0) > _ERR_LIMIT else 0.0
        util = q_hat - 0.3 * _COST[tier] - 2.0 * p_breach - err_pen
        if util > best_util:
            best_util, best_tier = util, tier
    return best_tier
