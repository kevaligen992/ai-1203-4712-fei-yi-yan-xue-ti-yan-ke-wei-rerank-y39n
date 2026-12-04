from __future__ import annotations

from typing import Sequence

from craft_workshop_rerank.session_slot_loader.contracts import WorkshopSessionSlot

from .contracts import (
    ColdStartDecisionReport,
    ColdStartFloorRule,
    ColdStartRuleConflict,
    SlotFloorAllocation,
)


def _rule_precedence_key(rule: ColdStartFloorRule) -> tuple[int, int, int, int, str]:
    return (
        -rule.priority,
        -rule.specificity_score,
        rule.guaranteed_top_rank,
        -rule.min_exposure_floor,
        rule.rule_id,
    )


class ColdStartFloorControlService:
    def __init__(
        self,
        rule_version: str,
        rules: Sequence[ColdStartFloorRule],
        open_days_threshold: int = 45,
        impressions_threshold: int = 300,
    ) -> None:
        self._rule_version = rule_version
        self._open_days_threshold = open_days_threshold
        self._impressions_threshold = impressions_threshold
        self._canonical_rules = self._validate_and_canonicalize(rules)

    @property
    def rule_version(self) -> str:
        return self._rule_version

    @property
    def canonical_rules(self) -> tuple[ColdStartFloorRule, ...]:
        return self._canonical_rules

    def _validate_and_canonicalize(
        self,
        rules: Sequence[ColdStartFloorRule],
    ) -> tuple[ColdStartFloorRule, ...]:
        seen_ids: set[str] = set()
        validated: list[ColdStartFloorRule] = []
        for rule in rules:
            if not rule.rule_id:
                raise ValueError("coldstart rule_id must be non-empty")
            if rule.rule_id in seen_ids:
                raise ValueError(f"duplicate coldstart rule_id: {rule.rule_id}")
            if rule.guaranteed_top_rank < 1:
                raise ValueError(f"rule {rule.rule_id} guaranteed_top_rank must be >= 1")
            if rule.min_exposure_floor < 0:
                raise ValueError(f"rule {rule.rule_id} min_exposure_floor must be >= 0")
            seen_ids.add(rule.rule_id)
            validated.append(rule)
        validated.sort(key=_rule_precedence_key)
        return tuple(validated)

    def is_coldstart_candidate(self, slot: WorkshopSessionSlot) -> bool:
        return (
            slot.open_days <= self._open_days_threshold
            or slot.historical_impressions < self._impressions_threshold
        )

    def rule_matches_slot(
        self,
        rule: ColdStartFloorRule,
        slot: WorkshopSessionSlot,
    ) -> bool:
        if slot.open_days > rule.max_open_days:
            return False
        if slot.historical_impressions > rule.max_impressions:
            return False
        if rule.match_heritage_tiers and slot.heritage_tier not in rule.match_heritage_tiers:
            return False
        if rule.match_street_sectors and slot.street_sector not in rule.match_street_sectors:
            return False
        if rule.match_craft_categories and slot.craft_category not in rule.match_craft_categories:
            return False
        return True

    def resolve_slot_floor(
        self,
        slot: WorkshopSessionSlot,
    ) -> tuple[SlotFloorAllocation, ColdStartRuleConflict | None]:
        if not self.is_coldstart_candidate(slot):
            return (
                SlotFloorAllocation(
                    slot_id=slot.slot_id,
                    workshop_id=slot.workshop_id,
                    is_coldstart=False,
                    applied_rule_id=None,
                    applied_priority=None,
                    guaranteed_top_rank=None,
                    min_exposure_floor=0,
                    score_boost=0.0,
                    matched_rule_ids=tuple(),
                ),
                None,
            )
        matched_rules = [rule for rule in self._canonical_rules if self.rule_matches_slot(rule, slot)]
        if not matched_rules:
            return (
                SlotFloorAllocation(
                    slot_id=slot.slot_id,
                    workshop_id=slot.workshop_id,
                    is_coldstart=True,
                    applied_rule_id=None,
                    applied_priority=None,
                    guaranteed_top_rank=None,
                    min_exposure_floor=0,
                    score_boost=0.0,
                    matched_rule_ids=tuple(),
                ),
                None,
            )
        matched_rules.sort(key=_rule_precedence_key)
        winner = matched_rules[0]
        suppressed = matched_rules[1:]
        conflict: ColdStartRuleConflict | None = None
        if suppressed:
            if winner.priority > suppressed[0].priority:
                basis = "explicit_priority_desc"
            elif winner.specificity_score > suppressed[0].specificity_score:
                basis = "specificity_tiebreak_desc"
            elif winner.guaranteed_top_rank < suppressed[0].guaranteed_top_rank:
                basis = "top_rank_tiebreak_asc"
            else:
                basis = "rule_id_lexicographic_asc"
            conflict = ColdStartRuleConflict(
                slot_id=slot.slot_id,
                workshop_id=slot.workshop_id,
                winning_rule_id=winner.rule_id,
                winning_priority=winner.priority,
                suppressed_rule_ids=tuple(rule.rule_id for rule in suppressed),
                resolution_basis=basis,
            )
        allocation = SlotFloorAllocation(
            slot_id=slot.slot_id,
            workshop_id=slot.workshop_id,
            is_coldstart=True,
            applied_rule_id=winner.rule_id,
            applied_priority=winner.priority,
            guaranteed_top_rank=winner.guaranteed_top_rank,
            min_exposure_floor=winner.min_exposure_floor,
            score_boost=winner.score_boost,
            matched_rule_ids=tuple(rule.rule_id for rule in matched_rules),
        )
        return allocation, conflict

    def evaluate_pool(
        self,
        slots: Sequence[WorkshopSessionSlot],
    ) -> ColdStartDecisionReport:
        ordered_slots = sorted(slots, key=lambda item: item.slot_id)
        allocations: list[SlotFloorAllocation] = []
        conflicts: list[ColdStartRuleConflict] = []
        coldstart_count = 0
        total_floor = 0
        for slot in ordered_slots:
            allocation, conflict = self.resolve_slot_floor(slot)
            allocations.append(allocation)
            if allocation.is_coldstart:
                coldstart_count += 1
            total_floor += allocation.min_exposure_floor
            if conflict is not None:
                conflicts.append(conflict)
        return ColdStartDecisionReport(
            rule_version=self._rule_version,
            allocations=tuple(allocations),
            rule_conflicts=tuple(conflicts),
            coldstart_slot_count=coldstart_count,
            total_floor_exposure=total_floor,
        )
