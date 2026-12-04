from __future__ import annotations

from dataclasses import replace
import itertools
import json
from pathlib import Path
import unittest

from craft_workshop_rerank.coldstart_floor_ctl import (
    ColdStartFloorControlService,
    ColdStartFloorRule,
)
from craft_workshop_rerank.session_slot_loader import SessionSlotLoaderService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_sample_rules() -> tuple[str, list[ColdStartFloorRule]]:
    raw = json.loads((PROJECT_ROOT / "sample_data/coldstart_floor_rules.json").read_text(encoding="utf-8"))
    return str(raw["rule_version"]), [ColdStartFloorRule.from_dict(item) for item in raw["rules"]]


def _load_normal_slots():
    policy = json.loads((PROJECT_ROOT / "configs/rerank_policy.json").read_text(encoding="utf-8"))
    loader = SessionSlotLoaderService(allowed_categories=policy["allowed_craft_categories"])
    payload = json.loads((PROJECT_ROOT / "sample_data/weekend_craft_slots.json").read_text(encoding="utf-8"))
    return loader.load_slots(payload).valid_slots


class TestColdStartFloorCtl(unittest.TestCase):
    def setUp(self) -> None:
        self.rule_version, self.rules = _load_sample_rules()
        self.slots = _load_normal_slots()

    def test_trap19_rule_order_permutations_produce_identical_decisions_and_conflicts(self) -> None:
        # TRAP-19: 多条保底规则同时命中同一冷启工坊，任意调整规则顺序裁决结果与冲突报告必须完全不变
        baseline_svc = ColdStartFloorControlService(self.rule_version, self.rules)
        baseline_dict = baseline_svc.evaluate_pool(self.slots).to_dict()
        for permuted_rules in itertools.permutations(self.rules):
            candidate_svc = ColdStartFloorControlService(self.rule_version, list(permuted_rules))
            candidate_dict = candidate_svc.evaluate_pool(self.slots).to_dict()
            self.assertEqual(candidate_dict, baseline_dict)

    def test_trap19_conflict_report_records_winner_and_suppressed_rules(self) -> None:
        # TRAP-19: 国家级扎染新店 SL-TD-201 同时命中多条规则，最高优先级 CS-RULE-NATIONAL-01 胜出并报告被压制规则
        svc = ColdStartFloorControlService(self.rule_version, self.rules)
        report = svc.evaluate_pool(self.slots)
        conflicts_by_slot = {conflict.slot_id: conflict for conflict in report.rule_conflicts}
        self.assertIn("SL-TD-201", conflicts_by_slot)
        td_conflict = conflicts_by_slot["SL-TD-201"]
        self.assertEqual(td_conflict.winning_rule_id, "CS-RULE-NATIONAL-01")
        self.assertIn("CS-RULE-DYE-CRAFT-03", td_conflict.suppressed_rule_ids)
        self.assertIn("CS-RULE-GENERAL-04", td_conflict.suppressed_rule_ids)
        self.assertEqual(td_conflict.resolution_basis, "explicit_priority_desc")

    def test_same_priority_tiebreak_uses_specificity_and_is_order_invariant(self) -> None:
        broad_rule = ColdStartFloorRule(
            rule_id="CS-TIE-BROAD",
            rule_name="泛匹配规则",
            priority=85,
            match_heritage_tiers=("national", "provincial", "municipal"),
            match_street_sectors=(),
            match_craft_categories=(),
            max_open_days=45,
            max_impressions=300,
            guaranteed_top_rank=5,
            min_exposure_floor=10,
            score_boost=0.10,
        )
        specific_rule = ColdStartFloorRule(
            rule_id="CS-TIE-SPECIFIC",
            rule_name="扎染专属规则",
            priority=85,
            match_heritage_tiers=("national",),
            match_street_sectors=("water_alley",),
            match_craft_categories=("tie_dye",),
            max_open_days=45,
            max_impressions=300,
            guaranteed_top_rank=3,
            min_exposure_floor=15,
            score_boost=0.18,
        )
        target_slot = next(slot for slot in self.slots if slot.slot_id == "SL-TD-201")
        alloc_ab, conflict_ab = ColdStartFloorControlService("v-tie", [broad_rule, specific_rule]).resolve_slot_floor(target_slot)
        alloc_ba, conflict_ba = ColdStartFloorControlService("v-tie", [specific_rule, broad_rule]).resolve_slot_floor(target_slot)
        self.assertEqual(alloc_ab, alloc_ba)
        self.assertEqual(conflict_ab, conflict_ba)
        self.assertEqual(alloc_ab.applied_rule_id, "CS-TIE-SPECIFIC")
        self.assertIsNotNone(conflict_ab)
        assert conflict_ab is not None
        self.assertEqual(conflict_ab.resolution_basis, "specificity_tiebreak_desc")

    def test_mature_workshop_is_not_assigned_coldstart_floor(self) -> None:
        svc = ColdStartFloorControlService(self.rule_version, self.rules)
        mature_slot = next(slot for slot in self.slots if slot.slot_id == "SL-WC-101")
        alloc, conflict = svc.resolve_slot_floor(mature_slot)
        self.assertFalse(alloc.is_coldstart)
        self.assertIsNone(alloc.applied_rule_id)
        self.assertEqual(alloc.min_exposure_floor, 0)
        self.assertIsNone(conflict)

    def test_duplicate_rule_id_raises_validation_error(self) -> None:
        dup_rules = [self.rules[0], self.rules[0]]
        with self.assertRaises(ValueError):
            ColdStartFloorControlService("v-dup", dup_rules)

    def test_coldstart_slot_with_no_matching_rule_keeps_zero_floor(self) -> None:
        restrictive_rule = ColdStartFloorRule(
            rule_id="CS-ONLY-CLO",
            rule_name="仅限景泰蓝",
            priority=90,
            match_heritage_tiers=("national",),
            match_street_sectors=(),
            match_craft_categories=("cloisonne",),
            max_open_days=30,
            max_impressions=200,
            guaranteed_top_rank=3,
            min_exposure_floor=12,
            score_boost=0.15,
        )
        svc = ColdStartFloorControlService("v-restrict", [restrictive_rule])
        dye_cold_slot = next(slot for slot in self.slots if slot.slot_id == "SL-TD-201")
        alloc, conflict = svc.resolve_slot_floor(dye_cold_slot)
        self.assertTrue(alloc.is_coldstart)
        self.assertIsNone(alloc.applied_rule_id)
        self.assertEqual(alloc.min_exposure_floor, 0)
        self.assertIsNone(conflict)

    def test_evaluate_pool_counts_coldstart_and_total_floor_exposure(self) -> None:
        svc = ColdStartFloorControlService(self.rule_version, self.rules)
        report = svc.evaluate_pool(self.slots)
        self.assertEqual(report.coldstart_slot_count, 5)
        self.assertGreater(report.total_floor_exposure, 0)
        self.assertEqual(
            report.total_floor_exposure,
            sum(item.min_exposure_floor for item in report.allocations),
        )
        extra_cold = replace(self.slots[0], slot_id="SL-NEW-X", open_days=5, historical_impressions=10)
        self.assertTrue(svc.is_coldstart_candidate(extra_cold))


if __name__ == "__main__":
    unittest.main()
