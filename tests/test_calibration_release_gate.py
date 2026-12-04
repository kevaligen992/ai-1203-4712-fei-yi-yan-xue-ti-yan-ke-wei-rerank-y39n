from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from craft_workshop_rerank.artisan_debias_scorer import fit_temperature_scaling
from craft_workshop_rerank.calibration_release_gate import (
    CalibrationReleaseGateError,
    CalibrationReleaseGateService,
    ClickSample,
)
from craft_workshop_rerank.config_loader import build_calibration_gate, load_runtime_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CANDIDATE_VERSION = "ips-temp-v4.0"
WEEKEND_BOARD = "board_qinghe_weekend"
OFFPEAK_BOARD = "board_qinghe_offpeak"


def _load_samples() -> list[dict]:
    payload = json.loads(
        (PROJECT_ROOT / "sample_data" / "calibration_click_samples.json").read_text(encoding="utf-8")
    )
    return list(payload["samples"])


class CalibrationReleaseGateTestBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.data_root = Path(self._tmp_dir.name)
        self.config = load_runtime_config(config_dir=PROJECT_ROOT / "configs")
        self.gate = build_calibration_gate(
            config=self.config,
            state_path=self.data_root / "calibration_release_gate.json",
        )

    def tearDown(self) -> None:
        self._tmp_dir.cleanup()

    def _bootstrap_full_release(self) -> None:
        self.gate.ingest_samples(_load_samples())
        self.gate.fit_candidate(
            CANDIDATE_VERSION,
            [WEEKEND_BOARD, OFFPEAK_BOARD],
        )
        self.gate.evaluate_acceptance(CANDIDATE_VERSION, WEEKEND_BOARD)
        self.gate.evaluate_acceptance(CANDIDATE_VERSION, OFFPEAK_BOARD)
        self.gate.publish_candidate(CANDIDATE_VERSION)


class TestCohortIsolation(CalibrationReleaseGateTestBase):
    def test_trap60_fit_and_acceptance_workshops_are_physically_disjoint(self) -> None:
        # 同一工坊同时出现在拟合群与验收群 -> 直接拒绝接入，杜绝样本泄漏。
        leaking = [
            ClickSample("S1", "WS-SHARED-1", WEEKEND_BOARD, "main_lane", "fit", 1.2, 1),
            ClickSample("S2", "WS-SHARED-1", WEEKEND_BOARD, "main_lane", "acceptance", -0.8, 0),
        ]
        with self.assertRaises(CalibrationReleaseGateError) as ctx:
            self.gate.ingest_samples(leaking)
        self.assertIn("leakage", str(ctx.exception))

    def test_trap60_fit_uses_only_fit_workshops_and_matches_temperature_oracle(self) -> None:
        self.gate.ingest_samples(_load_samples())
        candidate = self.gate.fit_candidate(
            CANDIDATE_VERSION,
            [WEEKEND_BOARD, OFFPEAK_BOARD],
        )
        fit_samples = [
            sample
            for sample in self.gate.state.samples
            if sample.cohort == "fit" and not sample.withdrawn
        ]
        expected_temp = fit_temperature_scaling(
            logits=[sample.logit for sample in fit_samples],
            binary_labels=[sample.label for sample in fit_samples],
        )
        self.assertEqual(candidate.fitted_temperature, expected_temp)
        # 候选记录的拟合工坊集合与验收工坊集合零交集。
        acceptance_workshops = {
            sample.workshop_id
            for sample in self.gate.state.samples
            if sample.cohort == "acceptance"
        }
        self.assertEqual(
            set(candidate.fit_workshop_ids) & acceptance_workshops,
            set(),
        )
        self.assertNotEqual(candidate.fit_sample_digest, "")

    def test_trap60_acceptance_evaluation_rejects_overlapping_workshops(self) -> None:
        clean_samples = _load_samples()
        self.gate.ingest_samples(clean_samples)
        self.gate.fit_candidate(CANDIDATE_VERSION, [WEEKEND_BOARD])
        # 强行注入一条来自拟合工坊的“验收”样本 -> 验收必须报错而不是静默放行。
        fit_workshop = self.gate.state.candidates[0].fit_workshop_ids[0]
        with self.assertRaises(CalibrationReleaseGateError):
            self.gate.ingest_samples(
                [
                    ClickSample(
                        "S-LEAK",
                        fit_workshop,
                        WEEKEND_BOARD,
                        "main_lane",
                        "acceptance",
                        0.4,
                        1,
                    ).to_dict()
                ]
            )

    def test_unknown_board_and_zone_are_rejected_on_ingest(self) -> None:
        with self.assertRaises(CalibrationReleaseGateError):
            self.gate.ingest_samples(
                [ClickSample("SX", "WS-X", "board_not_registered", "main_lane", "fit", 0.1, 0).to_dict()]
            )
        with self.assertRaises(CalibrationReleaseGateError):
            self.gate.ingest_samples(
                [ClickSample("SY", "WS-Y", WEEKEND_BOARD, "zone_not_registered", "fit", 0.1, 0).to_dict()]
            )

    def test_duplicate_sample_ids_are_rejected(self) -> None:
        sample = ClickSample("SD", "WS-D", WEEKEND_BOARD, "main_lane", "fit", 0.1, 0).to_dict()
        self.gate.ingest_samples([sample])
        with self.assertRaises(CalibrationReleaseGateError):
            self.gate.ingest_samples([dict(sample)])


class TestWithdrawalInvalidation(CalibrationReleaseGateTestBase):
    def test_trap61_withdrawal_concurrent_with_publish_blocks_release(self) -> None:
        self._bootstrap_full_release()
        decision = self.gate.resolve_coverage(CANDIDATE_VERSION, WEEKEND_BOARD)
        self.assertTrue(decision.new_version_active)

        # 样本撤回与发布并发：旧验收结论绑定的样本摘要立即漂移。
        withdrawn = self.gate.withdraw_samples(["ACC-WK-ML-H00", "ACC-WK-ML-H01"])
        self.assertEqual(withdrawn["withdrawn_count"], 2)
        verdict = self.gate._latest_verdict(CANDIDATE_VERSION, WEEKEND_BOARD)  # noqa: SLF001
        self.assertFalse(self.gate._is_verdict_fresh(verdict))  # noqa: SLF001

        republish = self.gate.publish_candidate(CANDIDATE_VERSION, [WEEKEND_BOARD])
        self.assertEqual(republish.status_code, "RELEASE_BLOCKED")
        self.assertEqual(republish.held_back_board_ids, (WEEKEND_BOARD,))
        self.assertIn("ACCEPTANCE_VERDICT_STALE", republish.board_decisions[0].reason_codes)
        # 失效结论不得放行新版：覆盖裁决回退基线版本。
        coverage = self.gate.resolve_coverage(CANDIDATE_VERSION, WEEKEND_BOARD)
        self.assertEqual(coverage.effective_version, coverage.baseline_version)
        self.assertFalse(coverage.new_version_active)

    def test_trap61_re_evaluation_after_withdrawal_can_release_again(self) -> None:
        self._bootstrap_full_release()
        self.gate.withdraw_samples(["ACC-WK-ML-H00"])
        new_verdict = self.gate.evaluate_acceptance(CANDIDATE_VERSION, WEEKEND_BOARD)
        self.assertTrue(new_verdict.passed)
        self.assertIn("ACC-WK-ML-H00", new_verdict.withdrawn_sample_ids)
        republish = self.gate.publish_candidate(CANDIDATE_VERSION, [WEEKEND_BOARD])
        self.assertEqual(republish.status_code, "RELEASED")
        coverage = self.gate.resolve_coverage(CANDIDATE_VERSION, WEEKEND_BOARD)
        self.assertEqual(coverage.effective_version, CANDIDATE_VERSION)

    def test_withdraw_unknown_sample_raises(self) -> None:
        self.gate.ingest_samples(_load_samples())
        with self.assertRaises(CalibrationReleaseGateError):
            self.gate.withdraw_samples(["DOES-NOT-EXIST"])

    def test_publish_without_any_verdict_is_blocked(self) -> None:
        self.gate.ingest_samples(_load_samples())
        self.gate.fit_candidate(CANDIDATE_VERSION, [WEEKEND_BOARD])
        decision = self.gate.publish_candidate(CANDIDATE_VERSION, [WEEKEND_BOARD])
        self.assertEqual(decision.status_code, "RELEASE_BLOCKED")
        self.assertIn("NO_ACCEPTANCE_VERDICT", decision.board_decisions[0].reason_codes)
        self.assertEqual(decision.board_decisions[0].effective_version, "ips-temp-v3.1")


class TestBoardVersionPin(CalibrationReleaseGateTestBase):
    def test_trap62_same_pin_key_returns_identical_pin_across_calls(self) -> None:
        self._bootstrap_full_release()
        first = self.gate.pin_board_version(WEEKEND_BOARD, pin_key="BOARD-20261205")
        second = self.gate.pin_board_version(WEEKEND_BOARD, pin_key="BOARD-20261205")
        self.assertEqual(first, second)
        self.assertEqual(first.effective_version, CANDIDATE_VERSION)

    def test_trap62_pin_survives_service_restart_and_keeps_version(self) -> None:
        self._bootstrap_full_release()
        pin = self.gate.pin_board_version(WEEKEND_BOARD, pin_key="BOARD-PERSIST")
        reloaded = build_calibration_gate(
            config=self.config,
            state_path=self.data_root / "calibration_release_gate.json",
        )
        restored_pin = reloaded.pin_board_version(WEEKEND_BOARD, pin_key="BOARD-PERSIST")
        self.assertEqual(restored_pin.pin_digest, pin.pin_digest)
        self.assertEqual(restored_pin.effective_version, CANDIDATE_VERSION)

    def test_trap62_scorer_built_from_pin_uses_pinned_temperature_and_version(self) -> None:
        self._bootstrap_full_release()
        pin = self.gate.pin_board_version(WEEKEND_BOARD, pin_key="BOARD-SCORER")
        scorer = self.gate.build_scorer_for_pin(pin)
        self.assertEqual(scorer.params.propensity_param_version, CANDIDATE_VERSION)
        self.assertEqual(scorer.params.temperature, pin.fitted_temperature)
        baseline_pin = self.gate.pin_board_version(OFFPEAK_BOARD, pin_key="BOARD-COLD")
        baseline_scorer = self.gate.build_scorer_for_pin(baseline_pin)
        self.assertEqual(
            baseline_scorer.params.propensity_param_version,
            self.config.propensity_params.propensity_param_version,
        )
        self.assertEqual(baseline_scorer.params.temperature, self.config.propensity_params.temperature)


class TestCoverageDecision(CalibrationReleaseGateTestBase):
    def test_trap63_hot_board_releases_new_version_but_cold_board_falls_back(self) -> None:
        self._bootstrap_full_release()
        hot = self.gate.resolve_coverage(CANDIDATE_VERSION, WEEKEND_BOARD)
        self.assertTrue(hot.new_version_active)
        self.assertEqual(hot.effective_version, CANDIDATE_VERSION)
        self.assertEqual(hot.reason_codes, ("RELEASED",))

        cold = self.gate.resolve_coverage(CANDIDATE_VERSION, OFFPEAK_BOARD)
        self.assertFalse(cold.new_version_active)
        self.assertEqual(cold.effective_version, "ips-temp-v3.1")
        self.assertEqual(
            set(cold.insufficient_sample_zone_ids),
            {"east_arcade", "kiln_court"},
        )
        self.assertIn("ACCEPTANCE_INSUFFICIENT_SAMPLES", cold.reason_codes)

    def test_trap63_publish_receipt_states_actual_effective_version_per_board(self) -> None:
        self.gate.ingest_samples(_load_samples())
        self.gate.fit_candidate(CANDIDATE_VERSION, [WEEKEND_BOARD, OFFPEAK_BOARD])
        self.gate.evaluate_acceptance(CANDIDATE_VERSION, WEEKEND_BOARD)
        self.gate.evaluate_acceptance(CANDIDATE_VERSION, OFFPEAK_BOARD)
        decision = self.gate.publish_candidate(CANDIDATE_VERSION)
        self.assertEqual(decision.status_code, "PARTIALLY_RELEASED")
        by_board = {item.board_id: item for item in decision.board_decisions}
        self.assertEqual(by_board[WEEKEND_BOARD].effective_version, CANDIDATE_VERSION)
        self.assertEqual(by_board[OFFPEAK_BOARD].effective_version, "ips-temp-v3.1")
        receipt = decision.to_dict()
        self.assertEqual(receipt["released_board_ids"], [WEEKEND_BOARD])
        self.assertEqual(receipt["held_back_board_ids"], [OFFPEAK_BOARD])

    def test_trap63_zone_with_enough_samples_but_no_ece_gain_is_held(self) -> None:
        # 构造“原始概率已校准”的片区：logit=0（置信度 0.5）且正负例各半，
        # 原始 ECE 已为 0，温度缩放无法带来 >= min_ece_improvement 的增益，整榜驳回。
        samples: list[ClickSample] = []
        for idx in range(8):
            label = 1 if idx < 4 else 0
            samples.append(ClickSample(f"ZF-H{idx}", "WS-FIT-ZF", WEEKEND_BOARD, "main_lane", "fit", 0.0, label))
            samples.append(ClickSample(f"ZL-L{idx}", "WS-FIT-ZL", WEEKEND_BOARD, "water_alley", "fit", 0.0, 1 - label))
        for idx in range(8):
            label = 1 if idx < 4 else 0
            samples.append(
                ClickSample(f"ZA-H{idx}", "WS-ACC-ZA", WEEKEND_BOARD, "main_lane", "acceptance", 0.0, label)
            )
            samples.append(
                ClickSample(f"ZA-L{idx}", "WS-ACC-ZB", WEEKEND_BOARD, "water_alley", "acceptance", 0.0, 1 - label)
            )
        self.gate.ingest_samples([item.to_dict() for item in samples])
        self.gate.fit_candidate("ips-temp-z", [WEEKEND_BOARD])
        verdict = self.gate.evaluate_acceptance("ips-temp-z", WEEKEND_BOARD)
        self.assertFalse(verdict.passed)
        failed_zones = {stats.zone_id: stats for stats in verdict.zone_stats}
        self.assertTrue(failed_zones["main_lane"].has_enough_samples)
        self.assertFalse(failed_zones["main_lane"].ece_improved)
        self.assertLess(
            failed_zones["main_lane"].ece_improvement,
            self.config.calibration_gate.min_ece_improvement,
        )
        decision = self.gate.publish_candidate("ips-temp-z", [WEEKEND_BOARD])
        self.assertEqual(decision.status_code, "RELEASE_BLOCKED")
        reason_codes = decision.board_decisions[0].reason_codes
        self.assertTrue(
            any(code.startswith("ACCEPTANCE_ECE_NOT_IMPROVED") for code in reason_codes)
        )

    def test_verdict_digest_changes_when_samples_are_appended(self) -> None:
        self.gate.ingest_samples(_load_samples())
        self.gate.fit_candidate(CANDIDATE_VERSION, [WEEKEND_BOARD])
        verdict_before = self.gate.evaluate_acceptance(CANDIDATE_VERSION, WEEKEND_BOARD)
        self.gate.ingest_samples(
            [
                ClickSample(
                    "ACC-EXTRA-01",
                    "WS-ACC-WK-ML",
                    WEEKEND_BOARD,
                    "main_lane",
                    "acceptance",
                    1.1,
                    1,
                ).to_dict()
            ]
        )
        self.assertFalse(self.gate._is_verdict_fresh(verdict_before))  # noqa: SLF001


if __name__ == "__main__":
    unittest.main()
