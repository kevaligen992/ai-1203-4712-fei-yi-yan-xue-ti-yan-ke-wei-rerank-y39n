from __future__ import annotations

import json
from pathlib import Path
import unittest

from craft_workshop_rerank.session_slot_loader import (
    IntervalMode,
    SessionSlotLoaderService,
    check_interval_overlap,
    parse_iso_timestamp,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_CATEGORIES = (
    "wood_carving",
    "tie_dye",
    "pottery",
    "paper_cutting",
    "lacquerware",
    "bamboo_weaving",
    "embroidery",
    "cloisonne",
)


def _make_raw_slot(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "slot_id": "SL-BASE-01",
        "workshop_id": "WS-BASE-01",
        "workshop_name": "古巷木雕工坊",
        "session_code": "SAT-AM-01",
        "craft_category": "wood_carving",
        "heritage_tier": "national",
        "street_sector": "main_lane",
        "schedule_version": "v2026.12.a",
        "effective_start": "2026-12-05T09:30:00+08:00",
        "effective_end": "2026-12-05T11:00:00+08:00",
        "interval_mode": "half_open",
        "minutes_to_start": 30,
        "duration_minutes": 90,
        "capacity_seats": 16,
        "remaining_seats": 4,
        "unit_price_yuan": 148.0,
        "open_days": 90,
        "historical_impressions": 400,
        "historical_clicks": 60,
        "historical_slot_pos": 3,
        "bm25_lexical_score": 18.5,
        "semantic_cosine_score": 0.72,
        "craft_affinity_score": 3.4,
        "feature_vector": [0.7, 0.3, 0.5, 0.4],
        "relevance_grade": 2,
    }
    base.update(overrides)
    return base


class TestSessionSlotLoader(unittest.TestCase):
    def setUp(self) -> None:
        self.loader = SessionSlotLoaderService(allowed_categories=ALLOWED_CATEGORIES)

    def test_loads_normal_weekend_sample_without_quarantine(self) -> None:
        payload = json.loads((PROJECT_ROOT / "sample_data/weekend_craft_slots.json").read_text(encoding="utf-8"))
        report = self.loader.load_slots(payload)
        self.assertEqual(report.status_code, "OK")
        self.assertEqual(len(report.valid_slots), 12)
        self.assertEqual(len(report.quarantined_records), 0)
        self.assertEqual(len(report.overlap_conflicts), 0)

    def test_trap25_overlapping_schedule_versions_flagged_and_quarantined(self) -> None:
        # TRAP-25: 版本生效时间重叠必须显式检出冲突并隔离，禁止静默二选一
        slot_old = _make_raw_slot(
            slot_id="SL-V1",
            schedule_version="v1",
            effective_start="2026-12-05T09:30:00+08:00",
            effective_end="2026-12-05T11:00:00+08:00",
        )
        slot_new = _make_raw_slot(
            slot_id="SL-V2",
            schedule_version="v2",
            effective_start="2026-12-05T10:15:00+08:00",
            effective_end="2026-12-05T11:45:00+08:00",
        )
        report = self.loader.load_slots(
            {"reference_time": "2026-12-05T09:00:00+08:00", "district_zone": "lane_a", "slots": [slot_old, slot_new]}
        )
        self.assertEqual(report.status_code, "ALL_SLOTS_QUARANTINED")
        self.assertEqual(len(report.valid_slots), 0)
        self.assertEqual(len(report.overlap_conflicts), 1)
        conflict = report.overlap_conflicts[0]
        self.assertEqual(conflict.boundary_relation, "strict_interior_overlap")
        self.assertEqual({conflict.left_version, conflict.right_version}, {"v1", "v2"})
        self.assertTrue(all(rec.reason_code == "SCHEDULE_VERSION_OVERLAP" for rec in report.quarantined_records))

    def test_trap25_half_open_adjacent_intervals_do_not_conflict_but_closed_touch_does(self) -> None:
        # TRAP-25: 区间开闭声明区分半开相邻 [09:30, 11:00) 与 [11:00, 12:30) 不重叠，闭区间端点接触必报冲突
        t1 = parse_iso_timestamp("2026-12-05T09:30:00+08:00")
        t2 = parse_iso_timestamp("2026-12-05T11:00:00+08:00")
        t3 = parse_iso_timestamp("2026-12-05T12:30:00+08:00")
        overlaps_half, _, _, rel_half = check_interval_overlap(
            t1, t2, IntervalMode.HALF_OPEN, t2, t3, IntervalMode.HALF_OPEN
        )
        self.assertFalse(overlaps_half)
        self.assertEqual(rel_half, "disjoint")
        overlaps_closed, ov_start, ov_end, rel_closed = check_interval_overlap(
            t1, t2, IntervalMode.CLOSED, t2, t3, IntervalMode.CLOSED
        )
        self.assertTrue(overlaps_closed)
        self.assertEqual(rel_closed, "closed_endpoint_touch")
        self.assertEqual(ov_start, t2)
        self.assertEqual(ov_end, t2)

    def test_corrupted_sample_quarantines_dirty_rows_and_preserves_clean_rows(self) -> None:
        payload = json.loads((PROJECT_ROOT / "sample_data/corrupted_craft_slots.json").read_text(encoding="utf-8"))
        report = self.loader.load_slots(payload)
        self.assertEqual(report.status_code, "PARTIAL_WITH_QUARANTINE")
        self.assertEqual(len(report.overlap_conflicts), 1)
        valid_ids = {slot.slot_id for slot in report.valid_slots}
        self.assertIn("SL-CLEAN-01", valid_ids)
        self.assertIn("SL-CLEAN-02", valid_ids)
        self.assertIn("SL-OOD-NOISE", valid_ids)
        quarantined_ids = {rec.slot_id for rec in report.quarantined_records}
        self.assertIn("SL-BAD-SEAT", quarantined_ids)
        self.assertIn("SL-BAD-CAT", quarantined_ids)
        self.assertIn("SL-OVLP-01A", quarantined_ids)
        self.assertIn("SL-OVLP-01B", quarantined_ids)

    def test_rejects_duplicate_slot_ids_and_non_finite_scores(self) -> None:
        dup_a = _make_raw_slot(slot_id="SL-DUP-01", session_code="SAT-AM-01")
        dup_b = _make_raw_slot(slot_id="SL-DUP-01", session_code="SAT-PM-01")
        nan_slot = _make_raw_slot(slot_id="SL-NAN-01", bm25_lexical_score=float("nan"))
        report = self.loader.load_slots(
            {"reference_time": "2026-12-05T09:00:00+08:00", "district_zone": "lane_a", "slots": [dup_a, dup_b, nan_slot]}
        )
        self.assertEqual(len(report.valid_slots), 1)
        reason_codes = {rec.reason_code for rec in report.quarantined_records}
        self.assertIn("DUPLICATE_SLOT_ID", reason_codes)
        self.assertIn("INVALID_FIELD_VALUE", reason_codes)

    def test_rejects_missing_required_fields_and_invalid_time_range(self) -> None:
        missing_slot = _make_raw_slot(slot_id="SL-MISS-01")
        del missing_slot["workshop_name"]
        reversed_time = _make_raw_slot(
            slot_id="SL-REV-01",
            effective_start="2026-12-05T12:00:00+08:00",
            effective_end="2026-12-05T11:00:00+08:00",
        )
        report = self.loader.load_slots(
            {"reference_time": "2026-12-05T09:00:00+08:00", "district_zone": "lane_a", "slots": [missing_slot, reversed_time]}
        )
        self.assertEqual(len(report.valid_slots), 0)
        reasons_by_id = {rec.slot_id: rec.reason_code for rec in report.quarantined_records}
        self.assertEqual(reasons_by_id["SL-MISS-01"], "MISSING_REQUIRED_FIELD")
        self.assertEqual(reasons_by_id["SL-REV-01"], "INVALID_FIELD_VALUE")

    def test_handles_empty_slot_pool_explicitly(self) -> None:
        report = self.loader.load_slots(
            {"reference_time": "2026-12-05T09:00:00+08:00", "district_zone": "lane_a", "slots": []}
        )
        self.assertEqual(report.status_code, "EMPTY_SLOT_POOL")
        self.assertEqual(report.total_received, 0)
        self.assertEqual(len(report.valid_slots), 0)


if __name__ == "__main__":
    unittest.main()
