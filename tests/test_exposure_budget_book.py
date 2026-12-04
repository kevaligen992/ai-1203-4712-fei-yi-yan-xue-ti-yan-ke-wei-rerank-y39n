from __future__ import annotations

import json
from pathlib import Path
import unittest

from craft_workshop_rerank.craft_mmr_reranker import RankedSlotItem
from craft_workshop_rerank.exposure_budget_book import (
    BudgetConservationError,
    ExposureBudgetBookService,
    ExposureTargetSpec,
    allocate_largest_remainder,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestExposureBudgetBook(unittest.TestCase):
    def test_trap24_largest_remainder_eliminates_rounding_drift_and_conserves_total(self) -> None:
        # TRAP-24: 三等分 100 展位在各自四舍五入下合计 99 出现尾差，最大余额法必须精确守恒为 100
        targets = (
            ExposureTargetSpec("wood_carving", "wood_carving", weight=1.0),
            ExposureTargetSpec("tie_dye", "tie_dye", weight=1.0),
            ExposureTargetSpec("pottery", "pottery", weight=1.0),
        )
        report = allocate_largest_remainder(total_budget=100, targets=targets, plan_id="TRAP24-THIRD")
        self.assertTrue(report.conservation_verified)
        self.assertEqual(report.conservation_residual, 0)
        self.assertEqual(report.allocated_total, 100)
        self.assertEqual(report.naive_rounded_total, 99)
        self.assertEqual(report.naive_rounding_drift, -1)
        self.assertEqual(sum(entry.allocated_slots for entry in report.entries), 100)

    def test_trap24_street_booth_sample_prime_budget_conserves_with_category_floors(self) -> None:
        # TRAP-24: 街区质数总额 127 叠加 8 个工坊品类保底下限，分摊后严格守恒且全部满足下限
        raw = json.loads((PROJECT_ROOT / "sample_data/street_booth_budgets.json").read_text(encoding="utf-8"))
        service = ExposureBudgetBookService(default_total_budget=120)
        report = service.allocate_category_plan(
            category_weights=raw["category_weights"],
            category_min_floors=raw["category_min_floors"],
            total_budget=raw["total_exposure_slots"],
            plan_id=raw["plan_id"],
        )
        self.assertTrue(report.conservation_verified)
        self.assertEqual(report.allocated_total, 127)
        self.assertEqual(report.conservation_residual, 0)
        for entry in report.entries:
            self.assertGreaterEqual(entry.allocated_slots, entry.min_floor)

    def test_floor_exceeding_total_budget_raises_conservation_error(self) -> None:
        targets = (
            ExposureTargetSpec("cat_a", "wood_carving", weight=1.0, min_floor=40),
            ExposureTargetSpec("cat_b", "tie_dye", weight=1.0, min_floor=35),
        )
        with self.assertRaises(BudgetConservationError):
            allocate_largest_remainder(total_budget=50, targets=targets)

    def test_zero_weights_fall_back_to_uniform_largest_remainder(self) -> None:
        targets = (
            ExposureTargetSpec("slot_a", "wood_carving", weight=0.0),
            ExposureTargetSpec("slot_b", "tie_dye", weight=0.0),
            ExposureTargetSpec("slot_c", "pottery", weight=0.0),
        )
        report = allocate_largest_remainder(total_budget=10, targets=targets)
        self.assertEqual(report.allocated_total, 10)
        self.assertEqual([entry.allocated_slots for entry in report.entries], [4, 3, 3])

    def test_allocate_for_ranked_slots_scales_down_excessive_coldstart_floors_safely(self) -> None:
        ranked = (
            RankedSlotItem(1, "SL-1", "WS-1", "工坊1", "wood_carving", 0.9, 0.8, 0.0, True, True, 0.8, 0.8, 3),
            RankedSlotItem(2, "SL-2", "WS-2", "工坊2", "tie_dye", 0.85, 0.7, 0.1, True, False, 0.7, 0.7, 2),
        )
        service = ExposureBudgetBookService(default_total_budget=20)
        report = service.allocate_for_ranked_slots(
            ranked_items=ranked,
            coldstart_floors={"SL-1": 18, "SL-2": 18},
            total_budget=20,
        )
        self.assertTrue(report.conservation_verified)
        self.assertEqual(report.allocated_total, 20)

    def test_empty_targets_returns_empty_targets_status(self) -> None:
        report = allocate_largest_remainder(total_budget=0, targets=tuple())
        self.assertEqual(report.status_code, "EMPTY_TARGETS")
        self.assertTrue(report.conservation_verified)
        self.assertEqual(report.allocated_total, 0)

    def test_duplicate_target_key_or_negative_budget_raises_value_error(self) -> None:
        dup_targets = (
            ExposureTargetSpec("dup", "wood_carving", weight=1.0),
            ExposureTargetSpec("dup", "tie_dye", weight=2.0),
        )
        with self.assertRaises(ValueError):
            allocate_largest_remainder(total_budget=20, targets=dup_targets)
        with self.assertRaises(ValueError):
            allocate_largest_remainder(total_budget=-5, targets=dup_targets[:1])


if __name__ == "__main__":
    unittest.main()
