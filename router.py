"""Round 3 Candidate A: refined anti-confounder rules (fixes python/sql/extract collisions)."""

from schema import TIERS, RequestContext, Tier

ERR_LIMIT = 0.1
LAT_BASE: dict[Tier, float] = {"cheap": 220.0, "mid": 560.0, "strong": 1450.0}
LAT_SLOPE: dict[Tier, float] = {"cheap": 0.05, "mid": 0.11, "strong": 0.24}
LAT_BUFFER: dict[Tier, float] = {"cheap": 1.25, "mid": 1.18, "strong": 1.22}
RANK: dict[Tier, int] = {"cheap": 0, "mid": 1, "strong": 2}

EASY_CUES = (
    "summarize", "condense", "tl;dr", "bullet", "translate", "grammar",
    "sentiment", "beginner", "simple terms", "plain-english", "plain text",
    "tóm tắt", "dịch", "rút gọn", "what does", "stand for", "acronym",
    "tiny json", "syntax error", "spelling", "gạch đầu dòng",
    "one-paragraph", "1-sentence", "2-sentence", "difference between",
    "short ", "brief",
)
# Action-oriented medium cues (avoid bare "python"/"sql"/"extract" collisions).
MED_CUES = (
    "email", "parse the", "json object", "as valid json", "json with keys",
    "matching keys", "sql query", "python function", "typescript interface",
    "refactor", "checklist", "comparison table", "viết email", "soạn email",
    "tinh chỉnh", "kế hoạch", "validation helper",
)
HARD_CUES = (
    "deadlock", "race condition", "memory leak", "phantom", "write skew",
    "interleaving", "invariant", "prove", "proof", "counterexample",
    "combinatorial", "queueing", "amortized", "strict", "nested", "schema",
    "cross-field", "contradict", "conflict", "overlapping", "precedence",
    "carve-out", "liability", "deductible", "waiver", "indemnif", "clause",
    "hallucinat", "chứng minh", "bất biến", "phản ví dụ", "ngoại lệ",
    "chồng chéo", "chồng lấn", "điều khoản", "miễn trừ", "hồi tố", "quy chế",
    "tuyến tính", "đồng thời", "lỗi ", "edge case",
)


def _has_any(text: str, cues: tuple[str, ...]) -> bool:
    for c in cues:
        if c in text:
            return True
    return False


def _count_any(text: str, cues: tuple[str, ...]) -> int:
    n = 0
    for c in cues:
        if c in text:
            n += 1
    return n


def _est_safe_lat(tier: Tier, prompt_tokens: int) -> float:
    return (LAT_BASE[tier] + LAT_SLOPE[tier] * prompt_tokens) * LAT_BUFFER[tier]


def _pick_desired(ctx: RequestContext) -> Tier:
    text = ctx.prompt_text.lower()
    is_easy = _has_any(text, EASY_CUES)
    is_med = _has_any(text, MED_CUES)
    hard_n = _count_any(text, HARD_CUES)

    if ctx.history_turns >= 7:
        return "strong"
    if hard_n >= 2:
        return "strong"
    if hard_n == 1 and (ctx.prompt_tokens >= 200 or ctx.history_turns >= 2 or ctx.user_tier == "paid"):
        return "strong"

    # Explicit easy/summary/confounder cues stay on cheap unless genuine medium task cues appear.
    if is_easy and not is_med:
        return "cheap"
    if ("bullet" in text or "tl;dr" in text or "headlines" in text or "tóm tắt" in text) and not is_med:
        return "cheap"

    if is_med:
        return "mid"
    if ctx.history_turns >= 3:
        return "mid"
    if ctx.has_code_or_json and not is_easy:
        return "mid"
    if ctx.prompt_tokens >= 320 and ctx.user_tier == "paid":
        return "mid"
    if ctx.prompt_tokens >= 480:
        return "mid"
    return "cheap"


def route(ctx: RequestContext) -> Tier:
    desired = _pick_desired(ctx)
    rates = ctx.current_error_rate
    feasible = [
        t for t in TIERS
        if rates.get(t, 0.0) <= ERR_LIMIT
        and _est_safe_lat(t, ctx.prompt_tokens) <= ctx.sla_max_ms
    ]
    if desired in feasible:
        return desired
    if feasible:
        dr = RANK[desired]
        higher = [t for t in feasible if RANK[t] > dr]
        if higher:
            return min(higher, key=lambda t: RANK[t])
        return max(feasible, key=lambda t: RANK[t])

    healthy = [t for t in TIERS if rates.get(t, 0.0) <= ERR_LIMIT]
    if healthy:
        return min(healthy, key=lambda t: _est_safe_lat(t, ctx.prompt_tokens))
    return min(TIERS, key=lambda t: (rates.get(t, 1.0), RANK[t]))
