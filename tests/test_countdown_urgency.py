from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import unittest

from craft_workshop_rerank.countdown_urgency import (
    CountdownUrgencyService,
    UrgencyModelConfig,
    high_precision_logsumexp,
    high_precision_softmax,
    stable_logsumexp,
    stable_softmax,
)
from craft_workshop_rerank.session_slot_loader import SessionSlotLoaderService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _load_normal_slots():
    policy = json.loads((PROJECT_ROOT / "configs/rerank_policy.json").read_text(encoding="utf-8"))
    loader = SessionSlotLoaderService(allowed_categories=policy["allowed_craft_categories"])
    payload = json.loads((PROJECT_ROOT / "sample_data/weekend_craft_slots.json").read_text(encoding="utf-8"))
    return loader.load_slots(payload).valid_slots


class TestCountdownUrgency(unittest.TestCase):
    def setUp(self) -> None:
        self.service = CountdownUrgencyService(UrgencyModelConfig())
        self.slots = _load_normal_slots()

    def test_trap31_extreme_plus_minus_500_logits_stable_and_matches_decimal_oracle(self) -> None:
        # TRAP-31: 极端 ±500 Logits 不可产生 NaN/Inf，且与高精度 Decimal 参考误差 < 1e-6
        extreme_logits = [500.0, 499.5, 498.0, 0.0, -500.0, -900.0]
        lse_val = stable_logsumexp(extreme_logits)
        oracle_lse = float(high_precision_logsumexp(extreme_logits))
        self.assertTrue(math.isfinite(lse_val))
        self.assertLess(abs(lse_val - oracle_lse), 1e-6)
        probs = stable_softmax(extreme_logits, temperature=1.0)
        oracle_probs = high_precision_softmax(extreme_logits, temperature=1.0)
        self.assertTrue(all(math.isfinite(val) for val in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=10)
        for actual, expected in zip(probs, oracle_probs):
            self.assertLess(abs(actual - expected), 1e-6)

    def test_trap31_all_deep_negative_logits_do_not_underflow_to_nan(self) -> None:
        # TRAP-31: 全极小负 Logits [-800, -801, -802] 下溢场景仍精确归一且无 0/0
        deep_neg = [-800.0, -801.0, -802.0]
        probs = stable_softmax(deep_neg, temperature=1.0)
        oracle_probs = high_precision_softmax(deep_neg, temperature=1.0)
        self.assertTrue(all(math.isfinite(val) for val in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=10)
        for actual, expected in zip(probs, oracle_probs):
            self.assertLess(abs(actual - expected), 1e-6)

    def test_imminent_scarce_slot_outranks_next_day_abundant_slot(self) -> None:
        report = self.service.score_slots(self.slots)
        score_map = report.score_map()
        imminent = score_map["SL-WC-101"]
        next_day = score_map["SL-TD-202"]
        self.assertEqual(imminent.urgency_band, "IMMINENT")
        self.assertEqual(next_day.urgency_band, "NEXT_DAY")
        self.assertGreater(imminent.softmax_weight, next_day.softmax_weight)
        self.assertAlmostEqual(report.softmax_sum, 1.0, places=8)

    def test_sold_out_slot_receives_penalty_and_sold_out_band(self) -> None:
        sold_out = replace(self.slots[0], slot_id="SL-SOLD-OUT", remaining_seats=0)
        available = replace(self.slots[1], slot_id="SL-OPEN", remaining_seats=4)
        report = self.service.score_slots([sold_out, available])
        score_map = report.score_map()
        self.assertEqual(score_map["SL-SOLD-OUT"].urgency_band, "SOLD_OUT")
        self.assertLess(score_map["SL-SOLD-OUT"].softmax_weight, 1e-6)
        self.assertGreater(score_map["SL-OPEN"].softmax_weight, 0.999)

    def test_custom_extreme_override_via_score_slots_stays_finite(self) -> None:
        overrides = {
            self.slots[0].slot_id: 520.0,
            self.slots[1].slot_id: -520.0,
        }
        report = self.service.score_slots(self.slots, extra_logit_overrides=overrides)
        self.assertEqual(report.status_code, "OK")
        self.assertTrue(math.isfinite(report.logsumexp_value))
        self.assertAlmostEqual(report.softmax_sum, 1.0, places=9)

    def test_empty_input_returns_empty_candidates_status(self) -> None:
        report = self.service.score_slots([])
        self.assertEqual(report.status_code, "EMPTY_CANDIDATES")
        self.assertEqual(len(report.slot_scores), 0)

    def test_invalid_temperature_or_nan_logit_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            stable_softmax([1.0, 2.0], temperature=0.0)
        with self.assertRaises(ValueError):
            stable_logsumexp([1.0, float("nan")])


if __name__ == "__main__":
    unittest.main()
