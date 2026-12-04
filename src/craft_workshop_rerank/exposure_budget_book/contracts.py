from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class BudgetConservationError(RuntimeError):
    pass


@dataclass(frozen=True)
class ExposureTargetSpec:
    target_key: str
    craft_category: str
    weight: float
    min_floor: int = 0
    is_coldstart: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_key": self.target_key,
            "craft_category": self.craft_category,
            "weight": round(self.weight, 6),
            "min_floor": self.min_floor,
            "is_coldstart": self.is_coldstart,
        }


@dataclass(frozen=True)
class ExposureAllocationEntry:
    target_key: str
    craft_category: str
    weight: float
    min_floor: int
    exact_quota: float
    floor_quota: int
    fractional_remainder: float
    allocated_slots: int
    naive_rounded_slots: int
    is_coldstart: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_key": self.target_key,
            "craft_category": self.craft_category,
            "weight": round(self.weight, 6),
            "min_floor": self.min_floor,
            "exact_quota": round(self.exact_quota, 6),
            "floor_quota": self.floor_quota,
            "fractional_remainder": round(self.fractional_remainder, 6),
            "allocated_slots": self.allocated_slots,
            "naive_rounded_slots": self.naive_rounded_slots,
            "is_coldstart": self.is_coldstart,
        }


@dataclass(frozen=True)
class ExposureBudgetBookReport:
    plan_id: str
    total_budget: int
    allocated_total: int
    naive_rounded_total: int
    naive_rounding_drift: int
    conservation_residual: int
    conservation_verified: bool
    status_code: str
    entries: tuple[ExposureAllocationEntry, ...]
    category_totals: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan_id": self.plan_id,
            "total_budget": self.total_budget,
            "allocated_total": self.allocated_total,
            "naive_rounded_total": self.naive_rounded_total,
            "naive_rounding_drift": self.naive_rounding_drift,
            "conservation_residual": self.conservation_residual,
            "conservation_verified": self.conservation_verified,
            "status_code": self.status_code,
            "category_totals": dict(self.category_totals),
            "entries": [entry.to_dict() for entry in self.entries],
        }
