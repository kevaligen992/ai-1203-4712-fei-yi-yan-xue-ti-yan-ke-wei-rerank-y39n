from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from craft_workshop_rerank.craft_mmr_reranker import (
    MmrRerankResult,
    RankedSlotItem,
    RankingQualityMetrics,
)
from craft_workshop_rerank.exposure_budget_book import (
    ExposureTargetSpec,
    allocate_largest_remainder,
)
from craft_workshop_rerank.workshop_rank_audit import (
    WorkshopRankAuditService,
    atomic_write_json,
    compute_canonical_digest,
)


def _sample_rerank_result() -> MmrRerankResult:
    ranked = (
        RankedSlotItem(1, "SL-WC-101", "WS-WOOD-01", "松烟东阳木雕工坊", "wood_carving", 0.91, 0.59, 0.0, False, False, 0.72, 0.95, 3),
        RankedSlotItem(2, "SL-TD-201", "WS-DYE-01", "蓝靛草木扎染小院", "tie_dye", 0.89, 0.55, 0.14, True, True, 0.70, 0.88, 3),
    )
    metrics = RankingQualityMetrics("OK", True, 0, 2, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    return MmrRerankResult(
        request_id="REQ-AUDIT",
        status_code="OK",
        ranked_items=ranked,
        excluded_ood_ids=("SL-OOD-NOISE",),
        quality_metrics=metrics,
        category_counts={"wood_carving": 1, "tie_dye": 1},
    )


class TestWorkshopRankAudit(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp_dir.name)
        self.audit = WorkshopRankAuditService(
            db_path=self.root / "audit.sqlite3",
            snapshot_dir=self.root / "snapshots",
        )
        self.rerank_res = _sample_rerank_result()
        self.budget_res = allocate_largest_remainder(
            total_budget=50,
            targets=(
                ExposureTargetSpec("SL-WC-101", "wood_carving", 1.2, min_floor=0),
                ExposureTargetSpec("SL-TD-201", "tie_dye", 1.1, min_floor=16, is_coldstart=True),
            ),
            plan_id="PLAN-AUDIT",
        )

    def tearDown(self) -> None:
        self._tmp_dir.cleanup()

    def test_sqlite_database_uses_wal_journal_mode(self) -> None:
        self.assertEqual(self.audit.journal_mode, "wal")

    def test_record_run_writes_sqlite_row_and_atomic_json_snapshot(self) -> None:
        entry = self.audit.record_rerank_run(
            district_zone="qinghe_heritage_lane",
            policy_version="rerank-policy-2026.12.r1",
            policy_hash="abcd1234efgh5678",
            coldstart_rule_version="coldstart-floor-v2.4",
            propensity_param_version="ips-temp-v3.1",
            input_payload={"slots": ["SL-WC-101", "SL-TD-201"]},
            valid_slot_count=2,
            quarantined_count=1,
            overlap_conflict_count=1,
            rerank_result=self.rerank_res,
            budget_report=self.budget_res,
            run_id="RUN-AUDIT-001",
        )
        snapshot_file = Path(entry.snapshot_path)
        self.assertTrue(snapshot_file.is_file())
        stored = self.audit.get_run_record("RUN-AUDIT-001")
        self.assertIsNotNone(stored)
        assert stored is not None
        self.assertEqual(stored["coldstart_rule_version"], "coldstart-floor-v2.4")
        self.assertEqual(stored["propensity_param_version"], "ips-temp-v3.1")
        self.assertTrue(stored["conservation_verified"])

    def test_verify_replay_passes_on_intact_snapshot_and_detects_tampering(self) -> None:
        entry = self.audit.record_rerank_run(
            district_zone="qinghe_heritage_lane",
            policy_version="rerank-policy-2026.12.r1",
            policy_hash="abcd1234efgh5678",
            coldstart_rule_version="coldstart-floor-v2.4",
            propensity_param_version="ips-temp-v3.1",
            input_payload={"slots": ["SL-WC-101"]},
            valid_slot_count=2,
            quarantined_count=0,
            overlap_conflict_count=0,
            rerank_result=self.rerank_res,
            budget_report=self.budget_res,
            run_id="RUN-REPLAY-002",
        )
        verified = self.audit.verify_replay("RUN-REPLAY-002")
        self.assertEqual(verified.status_code, "REPLAY_VERIFIED")
        self.assertTrue(verified.digest_matched)
        snapshot_path = Path(entry.snapshot_path)
        tampered = json.loads(snapshot_path.read_text(encoding="utf-8"))
        tampered["canonical_output"]["policy_version"] = "tampered-version"
        atomic_write_json(snapshot_path, tampered)
        broken = self.audit.verify_replay("RUN-REPLAY-002")
        self.assertEqual(broken.status_code, "DIGEST_MISMATCH")
        self.assertFalse(broken.digest_matched)

    def test_list_runs_filters_by_coldstart_and_propensity_versions(self) -> None:
        self.audit.record_rerank_run(
            district_zone="lane_a",
            policy_version="p1",
            policy_hash="h1",
            coldstart_rule_version="cs-v1",
            propensity_param_version="prop-v1",
            input_payload={"k": 1},
            valid_slot_count=2,
            quarantined_count=0,
            overlap_conflict_count=0,
            rerank_result=self.rerank_res,
            budget_report=self.budget_res,
            run_id="RUN-V1",
        )
        self.audit.record_rerank_run(
            district_zone="lane_a",
            policy_version="p2",
            policy_hash="h2",
            coldstart_rule_version="cs-v2",
            propensity_param_version="prop-v2",
            input_payload={"k": 2},
            valid_slot_count=2,
            quarantined_count=0,
            overlap_conflict_count=0,
            rerank_result=self.rerank_res,
            budget_report=self.budget_res,
            run_id="RUN-V2",
        )
        filtered = self.audit.list_runs(coldstart_rule_version="cs-v2", propensity_param_version="prop-v2")
        self.assertEqual([item.run_id for item in filtered], ["RUN-V2"])

    def test_verify_replay_handles_missing_run_and_missing_snapshot(self) -> None:
        missing = self.audit.verify_replay("RUN-UNKNOWN")
        self.assertEqual(missing.status_code, "RUN_NOT_FOUND")
        entry = self.audit.record_rerank_run(
            district_zone="lane_a",
            policy_version="p1",
            policy_hash="h1",
            coldstart_rule_version="cs-v1",
            propensity_param_version="prop-v1",
            input_payload={"k": 3},
            valid_slot_count=2,
            quarantined_count=0,
            overlap_conflict_count=0,
            rerank_result=self.rerank_res,
            budget_report=self.budget_res,
            run_id="RUN-DEL-SNAP",
        )
        Path(entry.snapshot_path).unlink()
        missing_snap = self.audit.verify_replay("RUN-DEL-SNAP")
        self.assertEqual(missing_snap.status_code, "SNAPSHOT_MISSING")
        self.assertFalse(missing_snap.snapshot_exists)

    def test_canonical_digest_is_key_order_independent(self) -> None:
        left = compute_canonical_digest({"alpha": 1, "beta": [2, 3]})
        right = compute_canonical_digest({"beta": [2, 3], "alpha": 1})
        self.assertEqual(left, right)


if __name__ == "__main__":
    unittest.main()
