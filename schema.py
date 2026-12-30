"""Shared schema contract for the Heuristic Multi-Model API Router."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, Mapping

Tier = Literal["cheap", "mid", "strong"]
TIERS: tuple[Tier, Tier, Tier] = ("cheap", "mid", "strong")


@dataclass(frozen=True)
class RequestContext:
    """Immutable routing context passed to router.route(ctx).

    `current_error_rate` is wrapped in `MappingProxyType` at construction time
    so candidate routers cannot mutate error rates in-place to evade penalties.
    """

    prompt_text: str
    prompt_tokens: int
    history_turns: int
    has_code_or_json: bool
    user_tier: Literal["free", "paid"]
    sla_max_ms: int
    current_error_rate: Mapping[str, float]

    def __post_init__(self) -> None:
        frozen_rates = MappingProxyType(
            {str(k): float(v) for k, v in dict(self.current_error_rate).items()}
        )
        object.__setattr__(self, "current_error_rate", frozen_rates)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RequestContext:
        """Construct a RequestContext from a JSONL dictionary record."""
        error_rates = {
            str(k): float(v) for k, v in dict(data["current_error_rate"]).items()
        }
        return cls(
            prompt_text=str(data["prompt_text"]),
            prompt_tokens=int(data["prompt_tokens"]),
            history_turns=int(data["history_turns"]),
            has_code_or_json=bool(data["has_code_or_json"]),
            user_tier=data["user_tier"],
            sla_max_ms=int(data["sla_max_ms"]),
            current_error_rate=error_rates,
        )
