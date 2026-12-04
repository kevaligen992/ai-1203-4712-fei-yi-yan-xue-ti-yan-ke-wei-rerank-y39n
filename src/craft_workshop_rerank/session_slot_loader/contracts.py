from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class IntervalMode(str, Enum):
    HALF_OPEN = "half_open"
    CLOSED = "closed"
    OPEN = "open"


@dataclass(frozen=True)
class WorkshopSessionSlot:
    slot_id: str
    workshop_id: str
    workshop_name: str
    session_code: str
    craft_category: str
    heritage_tier: str
    street_sector: str
    schedule_version: str
    effective_start: datetime
    effective_end: datetime
    interval_mode: IntervalMode
    minutes_to_start: float
    duration_minutes: int
    capacity_seats: int
    remaining_seats: int
    unit_price_yuan: float
    open_days: int
    historical_impressions: int
    historical_clicks: int
    historical_slot_pos: int
    bm25_lexical_score: float
    semantic_cosine_score: float
    craft_affinity_score: float
    feature_vector: tuple[float, ...]
    relevance_grade: int = 0

    @property
    def remaining_ratio(self) -> float:
        if self.capacity_seats <= 0:
            return 0.0
        return self.remaining_seats / float(self.capacity_seats)

    @property
    def schedule_group_key(self) -> tuple[str, str]:
        return (self.workshop_id, self.session_code)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "workshop_id": self.workshop_id,
            "workshop_name": self.workshop_name,
            "session_code": self.session_code,
            "craft_category": self.craft_category,
            "heritage_tier": self.heritage_tier,
            "street_sector": self.street_sector,
            "schedule_version": self.schedule_version,
            "effective_start": self.effective_start.isoformat(),
            "effective_end": self.effective_end.isoformat(),
            "interval_mode": self.interval_mode.value,
            "minutes_to_start": self.minutes_to_start,
            "duration_minutes": self.duration_minutes,
            "capacity_seats": self.capacity_seats,
            "remaining_seats": self.remaining_seats,
            "unit_price_yuan": self.unit_price_yuan,
            "open_days": self.open_days,
            "historical_impressions": self.historical_impressions,
            "historical_clicks": self.historical_clicks,
            "historical_slot_pos": self.historical_slot_pos,
            "bm25_lexical_score": self.bm25_lexical_score,
            "semantic_cosine_score": self.semantic_cosine_score,
            "craft_affinity_score": self.craft_affinity_score,
            "feature_vector": list(self.feature_vector),
            "relevance_grade": self.relevance_grade,
        }


@dataclass(frozen=True)
class ScheduleOverlapConflict:
    workshop_id: str
    session_code: str
    left_slot_id: str
    left_version: str
    right_slot_id: str
    right_version: str
    overlap_start: str
    overlap_end: str
    boundary_relation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "workshop_id": self.workshop_id,
            "session_code": self.session_code,
            "left_slot_id": self.left_slot_id,
            "left_version": self.left_version,
            "right_slot_id": self.right_slot_id,
            "right_version": self.right_version,
            "overlap_start": self.overlap_start,
            "overlap_end": self.overlap_end,
            "boundary_relation": self.boundary_relation,
        }


@dataclass(frozen=True)
class QuarantinedSlotRecord:
    raw_index: int
    slot_id: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "raw_index": self.raw_index,
            "slot_id": self.slot_id,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class SlotLoadReport:
    reference_time: str
    district_zone: str
    total_received: int
    valid_slots: tuple[WorkshopSessionSlot, ...] = field(default_factory=tuple)
    quarantined_records: tuple[QuarantinedSlotRecord, ...] = field(default_factory=tuple)
    overlap_conflicts: tuple[ScheduleOverlapConflict, ...] = field(default_factory=tuple)
    status_code: str = "OK"

    def to_dict(self) -> dict[str, Any]:
        return {
            "reference_time": self.reference_time,
            "district_zone": self.district_zone,
            "total_received": self.total_received,
            "valid_count": len(self.valid_slots),
            "quarantined_count": len(self.quarantined_records),
            "overlap_conflict_count": len(self.overlap_conflicts),
            "status_code": self.status_code,
            "valid_slots": [slot.to_dict() for slot in self.valid_slots],
            "quarantined_records": [rec.to_dict() for rec in self.quarantined_records],
            "overlap_conflicts": [conflict.to_dict() for conflict in self.overlap_conflicts],
        }
