from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import unittest

from craft_workshop_rerank.artisan_debias_scorer import (
    ArtisanDebiasScorerService,
    PropensityCalibrationParams,
    compute_expected_calibration_error,
    fit_temperature_scaling,
)
from craft_workshop_rerank.session_slot_loader import SessionSlotLoaderService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_params() -> PropensityCalibrationParams:
    raw = json.loads((PROJECT_ROOT / "configs/propensity_calibration.json").read_text(encoding="utf-8"))
    return PropensityCalibrationParams.from_dict(raw)


def _load_sample_slots(filename: str):
    policy = json.loads((PROJECT_ROOT / "configs/rerank_policy.json").read_text(encoding="utf-8"))
    loader = SessionSlotLoaderService(allowed_categories=policy["allowed_craft_categories"])
    payload = json.loads((PROJECT_ROOT / "sample_data" / filename).read_text(encoding="utf-8"))
    return loader.load_slots(payload).valid_slots


class TestArtisanDebiasScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.params = _load_params()
        self.scorer = ArtisanDebiasScorerService(self.params)
        self.normal_slots = _load_sample_slots("weekend_craft_slots.json")

    def test_trap50_scaling_bm25_channel_by_100x_preserves_fused_ranking(self) -> None:
        # TRAP-50: 放大单路异构召回原始分常数倍，RRF+分位数融合排序必须完全不变
        base_report = self.scorer.score_slots(self.normal_slots)
        scaled_slots = tuple(
            replace(slot, bm25_lexical_score=slot.bm25_lexical_score * 100.0)
            for slot in self.normal_slots
        )
        relaxed_params = replace(self.params, ood_distance_threshold=1000.0)
        relaxed_base = ArtisanDebiasScorerService(relaxed_params).score_slots(self.normal_slots)
        relaxed_scaled = ArtisanDebiasScorerService(relaxed_params).score_slots(scaled_slots)
        base_order = [item.slot_id for item in relaxed_base.scored_slots]
        scaled_order = [item.slot_id for item in relaxed_scaled.scored_slots]
        self.assertEqual(base_order, scaled_order)
        self.assertEqual(len(base_report.scored_slots), len(self.normal_slots))
        for left_item, right_item in zip(relaxed_base.scored_slots, relaxed_scaled.scored_slots):
            self.assertAlmostEqual(left_item.fused_rank_score, right_item.fused_rank_score, places=10)

    def test_trap50_ips_debiasing_lifts_tail_position_high_quality_workshop(self) -> None:
        # TRAP-50: 相同原始点击率下，历史排在第 10 位的尾部高质工坊去偏后 CTR 与融合排名高于历史第 1 位
        template = self.normal_slots[0]
        top_pos_slot = replace(
            template,
            slot_id="SL-TOP-POS",
            historical_slot_pos=1,
            historical_impressions=500,
            historical_clicks=90,
            bm25_lexical_score=18.0,
            semantic_cosine_score=0.75,
            craft_affinity_score=3.5,
        )
        tail_pos_slot = replace(
            template,
            slot_id="SL-TAIL-POS",
            historical_slot_pos=10,
            historical_impressions=500,
            historical_clicks=90,
            bm25_lexical_score=18.0,
            semantic_cosine_score=0.75,
            craft_affinity_score=3.5,
        )
        report = self.scorer.score_slots([top_pos_slot, tail_pos_slot])
        by_id = {item.slot_id: item for item in report.scored_slots}
        self.assertGreater(by_id["SL-TAIL-POS"].debiased_ctr, by_id["SL-TOP-POS"].debiased_ctr)
        self.assertEqual(report.scored_slots[0].slot_id, "SL-TAIL-POS")

    def test_trap44_temperature_scaling_reduces_ece_on_overconfident_logits(self) -> None:
        # TRAP-44: 未校准过自信 Logits 经温度缩放校准后 ECE 显著下降
        logits = [3.6, 3.2, 2.8, 2.4, 1.9, -1.8, -2.5, -3.1, 2.6, -2.2]
        labels = [1, 1, 0, 1, 0, 0, 1, 0, 1, 0]
        uncalibrated_probs = [1.0 / (1.0 + (2.718281828459045 ** (-val))) for val in logits]
        fitted_temp = fit_temperature_scaling(logits, labels)
        calibrated_probs = [1.0 / (1.0 + (2.718281828459045 ** (-val / fitted_temp))) for val in logits]
        raw_ece = compute_expected_calibration_error(uncalibrated_probs, labels, num_bins=5)
        cal_ece = compute_expected_calibration_error(calibrated_probs, labels, num_bins=5)
        self.assertGreater(fitted_temp, 1.2)
        self.assertLess(cal_ece, raw_ece)

    def test_trap44_ood_outlier_slot_is_rejected_not_high_confidence_admitted(self) -> None:
        # TRAP-44: 分布外高价商业摄影棚噪音即使 BM25 很高也必须触发 OOD_REJECTED 拒识
        corrupted_valid = _load_sample_slots("corrupted_craft_slots.json")
        report = self.scorer.score_slots(corrupted_valid)
        self.assertIn("SL-OOD-NOISE", report.ood_rejected_slot_ids)
        by_id = {item.slot_id: item for item in report.scored_slots}
        noise_score = by_id["SL-OOD-NOISE"]
        self.assertEqual(noise_score.decision_status, "OOD_REJECTED")
        self.assertGreater(noise_score.ood_distance, self.params.ood_distance_threshold)
        self.assertLessEqual(noise_score.calibrated_prob, 0.05)

    def test_propensity_weight_respects_min_floor_for_deep_positions(self) -> None:
        shallow_prop = self.scorer.compute_position_propensity(1)
        deep_prop = self.scorer.compute_position_propensity(500)
        self.assertAlmostEqual(shallow_prop, 1.0, places=6)
        self.assertAlmostEqual(deep_prop, self.params.min_propensity_floor, places=6)

    def test_empty_candidate_input_returns_safe_status(self) -> None:
        report = self.scorer.score_slots([])
        self.assertEqual(report.status_code, "EMPTY_CANDIDATES")
        self.assertEqual(len(report.scored_slots), 0)
        self.assertEqual(report.diagnostics.ood_rejected_count, 0)

    def test_zero_impression_coldstart_uses_bayesian_prior_without_zero_division(self) -> None:
        cold_slot = replace(
            self.normal_slots[0],
            slot_id="SL-ZERO-IMP",
            historical_impressions=0,
            historical_clicks=0,
            historical_slot_pos=12,
        )
        ips_weight, raw_ctr, debiased_ctr = self.scorer.compute_debiased_ctr(cold_slot)
        self.assertGreater(ips_weight, 1.0)
        self.assertAlmostEqual(raw_ctr, self.params.prior_ctr, places=6)
        self.assertAlmostEqual(debiased_ctr, self.params.prior_ctr, places=6)


if __name__ == "__main__":
    unittest.main()
