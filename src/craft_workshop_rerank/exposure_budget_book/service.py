from __future__ import annotations

from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from typing import Sequence

from craft_workshop_rerank.craft_mmr_reranker.contracts import RankedSlotItem

from .contracts import (
    BudgetConservationError,
    ExposureAllocationEntry,
    ExposureBudgetBookReport,
    ExposureTargetSpec,
)


def _to_positive_decimal(value: float, field_name: str) -> Decimal:
    dec_val = Decimal(str(value))
    if dec_val.is_nan() or dec_val.is_infinite() or dec_val < Decimal("0"):
        raise ValueError(f"{field_name} must be finite and non-negative, got {value!r}")
    return dec_val


def allocate_largest_remainder(
    total_budget: int,
    targets: Sequence[ExposureTargetSpec],
    plan_id: str = "default-exposure-plan",
) -> ExposureBudgetBookReport:
    if total_budget < 0:
        raise ValueError(f"total_budget must be >= 0, got {total_budget}")
    if not targets:
        return ExposureBudgetBookReport(
            plan_id=plan_id,
            total_budget=total_budget,
            allocated_total=0,
            naive_rounded_total=0,
            naive_rounding_drift=0,
            conservation_residual=total_budget,
            conservation_verified=(total_budget == 0),
            status_code="EMPTY_TARGETS",
            entries=tuple(),
            category_totals={},
        )
    seen_keys: set[str] = set()
    total_floor = 0
    dec_weights: list[Decimal] = []
    for spec in targets:
        if spec.target_key in seen_keys:
            raise ValueError(f"duplicate target_key in budget allocation: {spec.target_key}")
        if spec.min_floor < 0:
            raise ValueError(f"min_floor for {spec.target_key} must be >= 0")
        seen_keys.add(spec.target_key)
        total_floor += spec.min_floor
        dec_weights.append(_to_positive_decimal(spec.weight, f"weight[{spec.target_key}]"))
    if total_floor > total_budget:
        raise BudgetConservationError(
            f"sum of min_floor ({total_floor}) exceeds total_budget ({total_budget})"
        )
    weight_sum = sum(dec_weights, Decimal("0"))
    if weight_sum <= Decimal("0"):
        dec_weights = [Decimal("1") for _ in targets]
        weight_sum = Decimal(len(targets))
    distributable = total_budget - total_floor
    distributable_dec = Decimal(distributable)
    exact_shares: list[Decimal] = []
    base_extras: list[int] = []
    remainders: list[Decimal] = []
    naive_rounded_list: list[int] = []
    for spec, weight_dec in zip(targets, dec_weights):
        exact_extra = (distributable_dec * weight_dec) / weight_sum if distributable > 0 else Decimal("0")
        exact_total_quota = Decimal(spec.min_floor) + exact_extra
        floor_extra = int(exact_extra.to_integral_value(rounding=ROUND_FLOOR))
        frac_rem = exact_extra - Decimal(floor_extra)
        naive_val = int(exact_total_quota.to_integral_value(rounding=ROUND_HALF_UP))
        exact_shares.append(exact_total_quota)
        base_extras.append(floor_extra)
        remainders.append(frac_rem)
        naive_rounded_list.append(naive_val)
    remainder_seats = distributable - sum(base_extras)
    ranked_indices = sorted(
        range(len(targets)),
        key=lambda idx: (-remainders[idx], -dec_weights[idx], targets[idx].target_key),
    )
    final_allocations = [spec.min_floor + base for spec, base in zip(targets, base_extras)]
    for seat_idx in range(remainder_seats):
        chosen_idx = ranked_indices[seat_idx]
        final_allocations[chosen_idx] += 1
    entries: list[ExposureAllocationEntry] = []
    category_totals: dict[str, int] = {}
    for idx, spec in enumerate(targets):
        allocated = final_allocations[idx]
        if allocated < spec.min_floor:
            raise BudgetConservationError(
                f"target {spec.target_key} received {allocated} < min_floor {spec.min_floor}"
            )
        category_totals[spec.craft_category] = category_totals.get(spec.craft_category, 0) + allocated
        entries.append(
            ExposureAllocationEntry(
                target_key=spec.target_key,
                craft_category=spec.craft_category,
                weight=float(dec_weights[idx]),
                min_floor=spec.min_floor,
                exact_quota=float(exact_shares[idx]),
                floor_quota=spec.min_floor + base_extras[idx],
                fractional_remainder=float(remainders[idx]),
                allocated_slots=allocated,
                naive_rounded_slots=naive_rounded_list[idx],
                is_coldstart=spec.is_coldstart,
            )
        )
    allocated_total = sum(final_allocations)
    naive_total = sum(naive_rounded_list)
    residual = total_budget - allocated_total
    if residual != 0:
        raise BudgetConservationError(
            f"budget conservation failed: allocated={allocated_total}, expected={total_budget}"
        )
    return ExposureBudgetBookReport(
        plan_id=plan_id,
        total_budget=total_budget,
        allocated_total=allocated_total,
        naive_rounded_total=naive_total,
        naive_rounding_drift=naive_total - total_budget,
        conservation_residual=residual,
        conservation_verified=True,
        status_code="CONSERVED",
        entries=tuple(entries),
        category_totals=category_totals,
    )


class ExposureBudgetBookService:
    def __init__(self, default_total_budget: int = 120) -> None:
        if default_total_budget < 0:
            raise ValueError("default_total_budget must be >= 0")
        self._default_total_budget = default_total_budget

    def allocate_for_ranked_slots(
        self,
        ranked_items: Sequence[RankedSlotItem],
        coldstart_floors: dict[str, int] | None = None,
        total_budget: int | None = None,
        plan_id: str = "slot-exposure-book",
    ) -> ExposureBudgetBookReport:
        effective_budget = self._default_total_budget if total_budget is None else int(total_budget)
        if not ranked_items:
            return allocate_largest_remainder(effective_budget, [], plan_id=plan_id)
        floor_lookup = coldstart_floors or {}
        raw_floors = [max(int(floor_lookup.get(item.slot_id, 0)), 0) for item in ranked_items]
        floor_sum = sum(raw_floors)
        if floor_sum > effective_budget and floor_sum > 0:
            scale_factor = Decimal(effective_budget) / Decimal(floor_sum)
            adjusted_floors = [
                int((Decimal(floor_val) * scale_factor).to_integral_value(rounding=ROUND_FLOOR))
                for floor_val in raw_floors
            ]
        else:
            adjusted_floors = raw_floors
        specs: list[ExposureTargetSpec] = []
        for item, min_floor in zip(ranked_items, adjusted_floors):
            rank_decay = 1.0 / (1.0 + 0.18 * float(item.rank - 1))
            weight = max(0.05, (item.combined_utility + 0.5) * rank_decay)
            specs.append(
                ExposureTargetSpec(
                    target_key=item.slot_id,
                    craft_category=item.craft_category,
                    weight=weight,
                    min_floor=min_floor,
                    is_coldstart=item.is_coldstart,
                )
            )
        return allocate_largest_remainder(effective_budget, specs, plan_id=plan_id)

    def allocate_category_plan(
        self,
        category_weights: dict[str, float],
        category_min_floors: dict[str, int],
        total_budget: int,
        plan_id: str = "district-category-plan",
    ) -> ExposureBudgetBookReport:
        specs = [
            ExposureTargetSpec(
                target_key=category,
                craft_category=category,
                weight=float(weight),
                min_floor=int(category_min_floors.get(category, 0)),
                is_coldstart=False,
            )
            for category, weight in sorted(category_weights.items())
        ]
        return allocate_largest_remainder(total_budget, specs, plan_id=plan_id)
