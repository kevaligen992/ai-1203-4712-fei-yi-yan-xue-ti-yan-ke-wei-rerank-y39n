from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from craft_workshop_rerank import CraftWorkshopRerankPipeline, load_runtime_config
from craft_workshop_rerank.config_loader import load_coldstart_rules_file

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestEndToEndWorkflow(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.data_root = Path(self._tmp_dir.name)
        self.config = load_runtime_config(
            config_dir=PROJECT_ROOT / "configs",
            rules_file=PROJECT_ROOT / "sample_data/coldstart_floor_rules.json",
        )
        self.pipeline = CraftWorkshopRerankPipeline(
            config=self.config,
            db_path=self.data_root / "audit.sqlite3",
            snapshot_dir=self.data_root / "snapshots",
        )

    def tearDown(self) -> None:
        self._tmp_dir.cleanup()

    def test_full_pipeline_on_normal_weekend_craft_slots_conserves_budget_and_audits(self) -> None:
        payload = json.loads((PROJECT_ROOT / "sample_data/weekend_craft_slots.json").read_text(encoding="utf-8"))
        output = self.pipeline.execute(
            slot_payload=payload,
            top_k=8,
            total_exposure_budget=127,
            run_id="RUN-E2E-NORMAL",
        )
        self.assertEqual(output.load_report.status_code, "OK")
        self.assertEqual(len(output.rerank_result.ranked_items), 8)
        self.assertTrue(output.budget_report.conservation_verified)
        self.assertEqual(output.budget_report.allocated_total, 127)
        self.assertEqual(output.audit_entry.coldstart_rule_version, "coldstart-floor-v2.4")
        self.assertEqual(output.audit_entry.propensity_param_version, "ips-temp-v3.1")
        replay = self.pipeline.audit_service.verify_replay("RUN-E2E-NORMAL")
        self.assertEqual(replay.status_code, "REPLAY_VERIFIED")
        self.assertTrue(replay.digest_matched)

    def test_full_pipeline_on_corrupted_slots_quarantines_overlaps_and_rejects_ood(self) -> None:
        payload = json.loads((PROJECT_ROOT / "sample_data/corrupted_craft_slots.json").read_text(encoding="utf-8"))
        output = self.pipeline.execute(
            slot_payload=payload,
            top_k=5,
            total_exposure_budget=40,
            run_id="RUN-E2E-DIRTY",
        )
        self.assertEqual(output.load_report.status_code, "PARTIAL_WITH_QUARANTINE")
        self.assertEqual(len(output.load_report.overlap_conflicts), 1)
        self.assertIn("SL-OOD-NOISE", output.debias_report.ood_rejected_slot_ids)
        ranked_ids = [item.slot_id for item in output.rerank_result.ranked_items]
        self.assertEqual(set(ranked_ids), {"SL-CLEAN-01", "SL-CLEAN-02"})
        self.assertTrue(output.budget_report.conservation_verified)
        self.assertEqual(output.budget_report.allocated_total, 40)

    def test_pipeline_is_deterministic_under_reversed_coldstart_rules(self) -> None:
        payload = json.loads((PROJECT_ROOT / "sample_data/weekend_craft_slots.json").read_text(encoding="utf-8"))
        rule_ver, rules = load_coldstart_rules_file(PROJECT_ROOT / "sample_data/coldstart_floor_rules.json")
        run_forward = self.pipeline.execute(
            slot_payload=payload,
            custom_rules=rules,
            custom_rule_version=rule_ver,
            run_id="RUN-DET-FWD",
        )
        run_reversed = self.pipeline.execute(
            slot_payload=payload,
            custom_rules=tuple(reversed(rules)),
            custom_rule_version=rule_ver,
            run_id="RUN-DET-REV",
        )
        self.assertEqual(
            [item.slot_id for item in run_forward.rerank_result.ranked_items],
            [item.slot_id for item in run_reversed.rerank_result.ranked_items],
        )
        self.assertEqual(run_forward.budget_report.category_totals, run_reversed.budget_report.category_totals)

    def test_pipeline_handles_empty_slot_pool_gracefully(self) -> None:
        output = self.pipeline.execute(
            slot_payload={"reference_time": "2026-12-05T09:00:00+08:00", "district_zone": "empty_lane", "slots": []},
            total_exposure_budget=0,
            run_id="RUN-E2E-EMPTY",
        )
        self.assertEqual(output.load_report.status_code, "EMPTY_SLOT_POOL")
        self.assertEqual(output.rerank_result.status_code, "EMPTY_CANDIDATES")
        self.assertTrue(output.budget_report.conservation_verified)

    def test_coldstart_workshop_receives_top_exposure_and_floor_guarantee(self) -> None:
        payload = json.loads((PROJECT_ROOT / "sample_data/weekend_craft_slots.json").read_text(encoding="utf-8"))
        output = self.pipeline.execute(
            slot_payload=payload,
            top_k=8,
            total_exposure_budget=120,
            run_id="RUN-E2E-FLOOR",
        )
        top5_cold = [item for item in output.rerank_result.ranked_items[:5] if item.is_coldstart]
        self.assertGreaterEqual(len(top5_cold), 1)
        budget_by_slot = {entry.target_key: entry for entry in output.budget_report.entries}
        for cold_item in top5_cold:
            entry = budget_by_slot[cold_item.slot_id]
            self.assertGreaterEqual(entry.allocated_slots, entry.min_floor)


if __name__ == "__main__":
    unittest.main()
