from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class UrgencyModelConfig:
    half_life_minutes: float = 180.0
    scarcity_boost: float = 1.35
    temperature: float = 1.0
    imminent_window_minutes: float = 45.0
    imminent_bonus_logit: float = 1.25
    sold_out_penalty_logit: float = -40.0

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "UrgencyModelConfig":
        return cls(
            half_life_minutes=float(payload.get("urgency_half_life_minutes", 180.0)),
            scarcity_boost=float(payload.get("urgency_scarcity_boost", 1.35)),
            temperature=float(payload.get("urgency_temperature", 1.0)),
            imminent_window_minutes=float(payload.get("imminent_window_minutes", 45.0)),
            imminent_bonus_logit=float(payload.get("imminent_bonus_logit", 1.25)),
            sold_out_penalty_logit=float(payload.get("sold_out_penalty_logit", -40.0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "half_life_minutes": self.half_life_minutes,
            "scarcity_boost": self.scarcity_boost,
            "temperature": self.temperature,
            "imminent_window_minutes": self.imminent_window_minutes,
            "imminent_bonus_logit": self.imminent_bonus_logit,
            "sold_out_penalty_logit": self.sold_out_penalty_logit,
        }


@dataclass(frozen=True)
class SlotUrgencyScore:
    slot_id: str
    minutes_to_start: float
    remaining_ratio: float
    raw_urgency_logit: float
    scaled_logit: float
    softmax_weight: float
    normalized_urgency: float
    urgency_band: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "minutes_to_start": round(self.minutes_to_start, 3),
            "remaining_ratio": round(self.remaining_ratio, 6),
            "raw_urgency_logit": round(self.raw_urgency_logit, 6),
            "scaled_logit": round(self.scaled_logit, 6),
            "softmax_weight": round(self.softmax_weight, 8),
            "normalized_urgency": round(self.normalized_urgency, 6),
            "urgency_band": self.urgency_band,
        }


@dataclass(frozen=True)
class UrgencyBatchReport:
    slot_scores: tuple[SlotUrgencyScore, ...]
    logsumexp_value: float
    max_logit: float
    min_logit: float
    softmax_sum: float
    status_code: str = "OK"

    def score_map(self) -> dict[str, SlotUrgencyScore]:
        return {entry.slot_id: entry for entry in self.slot_scores}

    def to_dict(self) -> dict[str, Any]:
        return {
            "status_code": self.status_code,
            "slot_count": len(self.slot_scores),
            "logsumexp_value": round(self.logsumexp_value, 8),
            "max_logit": round(self.max_logit, 6),
            "min_logit": round(self.min_logit, 6),
            "softmax_sum": round(self.softmax_sum, 10),
            "slot_scores": [entry.to_dict() for entry in self.slot_scores],
        }
