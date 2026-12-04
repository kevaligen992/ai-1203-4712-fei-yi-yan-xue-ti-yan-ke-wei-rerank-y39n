from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ColdStartFloorRule:
    rule_id: str
    rule_name: str
    priority: int
    match_heritage_tiers: tuple[str, ...]
    match_street_sectors: tuple[str, ...]
    match_craft_categories: tuple[str, ...]
    max_open_days: int
    max_impressions: int
    guaranteed_top_rank: int
    min_exposure_floor: int
    score_boost: float

    @property
    def specificity_score(self) -> int:
        score = 0
        if self.match_craft_categories:
            score += 4
        if self.match_street_sectors:
            score += 2
        if self.match_heritage_tiers and len(self.match_heritage_tiers) < 3:
            score += 1
        return score

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ColdStartFloorRule":
        return cls(
            rule_id=str(payload["rule_id"]).strip(),
            rule_name=str(payload["rule_name"]).strip(),
            priority=int(payload["priority"]),
            match_heritage_tiers=tuple(str(item).strip().lower() for item in payload.get("match_heritage_tiers", [])),
            match_street_sectors=tuple(str(item).strip() for item in payload.get("match_street_sectors", [])),
            match_craft_categories=tuple(str(item).strip() for item in payload.get("match_craft_categories", [])),
            max_open_days=int(payload["max_open_days"]),
            max_impressions=int(payload["max_impressions"]),
            guaranteed_top_rank=int(payload["guaranteed_top_rank"]),
            min_exposure_floor=int(payload["min_exposure_floor"]),
            score_boost=float(payload["score_boost"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "priority": self.priority,
            "specificity_score": self.specificity_score,
            "match_heritage_tiers": list(self.match_heritage_tiers),
            "match_street_sectors": list(self.match_street_sectors),
            "match_craft_categories": list(self.match_craft_categories),
            "max_open_days": self.max_open_days,
            "max_impressions": self.max_impressions,
            "guaranteed_top_rank": self.guaranteed_top_rank,
            "min_exposure_floor": self.min_exposure_floor,
            "score_boost": self.score_boost,
        }


@dataclass(frozen=True)
class ColdStartRuleConflict:
    slot_id: str
    workshop_id: str
    winning_rule_id: str
    winning_priority: int
    suppressed_rule_ids: tuple[str, ...]
    resolution_basis: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "workshop_id": self.workshop_id,
            "winning_rule_id": self.winning_rule_id,
            "winning_priority": self.winning_priority,
            "suppressed_rule_ids": list(self.suppressed_rule_ids),
            "resolution_basis": self.resolution_basis,
        }


@dataclass(frozen=True)
class SlotFloorAllocation:
    slot_id: str
    workshop_id: str
    is_coldstart: bool
    applied_rule_id: str | None
    applied_priority: int | None
    guaranteed_top_rank: int | None
    min_exposure_floor: int
    score_boost: float
    matched_rule_ids: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "workshop_id": self.workshop_id,
            "is_coldstart": self.is_coldstart,
            "applied_rule_id": self.applied_rule_id,
            "applied_priority": self.applied_priority,
            "guaranteed_top_rank": self.guaranteed_top_rank,
            "min_exposure_floor": self.min_exposure_floor,
            "score_boost": round(self.score_boost, 6),
            "matched_rule_ids": list(self.matched_rule_ids),
        }


@dataclass(frozen=True)
class ColdStartDecisionReport:
    rule_version: str
    allocations: tuple[SlotFloorAllocation, ...]
    rule_conflicts: tuple[ColdStartRuleConflict, ...]
    coldstart_slot_count: int
    total_floor_exposure: int

    def allocation_map(self) -> dict[str, SlotFloorAllocation]:
        return {alloc.slot_id: alloc for alloc in self.allocations}

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_version": self.rule_version,
            "coldstart_slot_count": self.coldstart_slot_count,
            "conflict_count": len(self.rule_conflicts),
            "total_floor_exposure": self.total_floor_exposure,
            "allocations": [alloc.to_dict() for alloc in self.allocations],
            "rule_conflicts": [conflict.to_dict() for conflict in self.rule_conflicts],
        }
