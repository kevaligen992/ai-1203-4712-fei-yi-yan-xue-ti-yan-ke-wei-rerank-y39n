from __future__ import annotations

import math
from typing import Sequence

from craft_workshop_rerank.session_slot_loader.contracts import WorkshopSessionSlot

from .contracts import (
    CalibrationDiagnostics,
    DebiasScoringReport,
    DebiasedSlotScore,
    PropensityCalibrationParams,
)


def _stable_sigmoid(logit: float) -> float:
    if logit >= 0.0:
        exp_neg = math.exp(-min(logit, 60.0))
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(max(logit, -60.0))
    return exp_pos / (1.0 + exp_pos)


def compute_expected_calibration_error(
    probabilities: Sequence[float],
    binary_labels: Sequence[int],
    num_bins: int = 10,
) -> float:
    total = len(probabilities)
    if total == 0 or total != len(binary_labels):
        return 0.0
    bin_counts = [0 for _ in range(num_bins)]
    bin_prob_sums = [0.0 for _ in range(num_bins)]
    bin_label_sums = [0.0 for _ in range(num_bins)]
    for prob, label in zip(probabilities, binary_labels):
        clipped = min(max(float(prob), 0.0), 1.0)
        bin_idx = min(int(clipped * num_bins), num_bins - 1)
        bin_counts[bin_idx] += 1
        bin_prob_sums[bin_idx] += clipped
        bin_label_sums[bin_idx] += 1.0 if int(label) > 0 else 0.0
    ece = 0.0
    for count, prob_sum, label_sum in zip(bin_counts, bin_prob_sums, bin_label_sums):
        if count == 0:
            continue
        avg_conf = prob_sum / float(count)
        avg_acc = label_sum / float(count)
        ece += (float(count) / float(total)) * abs(avg_conf - avg_acc)
    return ece


def fit_temperature_scaling(
    logits: Sequence[float],
    binary_labels: Sequence[int],
    min_temp: float = 0.25,
    max_temp: float = 5.0,
    steps: int = 96,
) -> float:
    if not logits or len(logits) != len(binary_labels):
        return 1.0
    best_temp = 1.0
    best_nll = float("inf")
    step_size = (max_temp - min_temp) / float(max(steps - 1, 1))
    for step_idx in range(steps):
        candidate_temp = min_temp + step_idx * step_size
        nll = 0.0
        for logit, label in zip(logits, binary_labels):
            prob = _stable_sigmoid(logit / candidate_temp)
            clipped = min(max(prob, 1e-12), 1.0 - 1e-12)
            if int(label) > 0:
                nll -= math.log(clipped)
            else:
                nll -= math.log(1.0 - clipped)
        if nll < best_nll:
            best_nll = nll
            best_temp = candidate_temp
    return round(best_temp, 4)


def _rank_values_descending(
    keyed_values: Sequence[tuple[str, float]],
) -> tuple[dict[str, int], dict[str, float]]:
    total = len(keyed_values)
    if total == 0:
        return {}, {}
    ordered = sorted(keyed_values, key=lambda pair: (-pair[1], pair[0]))
    ranks: dict[str, int] = {}
    quantiles: dict[str, float] = {}
    idx = 0
    while idx < total:
        end_idx = idx
        base_val = ordered[idx][1]
        while end_idx + 1 < total and math.isclose(ordered[end_idx + 1][1], base_val, rel_tol=1e-12, abs_tol=1e-12):
            end_idx += 1
        avg_rank_one_based = (idx + end_idx) / 2.0 + 1.0
        int_rank = idx + 1
        quantile = 1.0 if total == 1 else (total - avg_rank_one_based) / float(total - 1)
        for tie_idx in range(idx, end_idx + 1):
            slot_id = ordered[tie_idx][0]
            ranks[slot_id] = int_rank
            quantiles[slot_id] = quantile
        idx = end_idx + 1
    return ranks, quantiles


class ArtisanDebiasScorerService:
    def __init__(self, params: PropensityCalibrationParams) -> None:
        self._params = params

    @property
    def params(self) -> PropensityCalibrationParams:
        return self._params

    def compute_position_propensity(self, slot_position: int) -> float:
        effective_pos = max(int(slot_position), 1)
        raw_propensity = 1.0 / (float(effective_pos) ** self._params.position_decay_gamma)
        return max(self._params.min_propensity_floor, min(1.0, raw_propensity))

    def compute_debiased_ctr(self, slot: WorkshopSessionSlot) -> tuple[float, float, float]:
        propensity = self.compute_position_propensity(slot.historical_slot_pos)
        ips_weight = 1.0 / propensity
        impressions = float(slot.historical_impressions)
        clicks = float(slot.historical_clicks)
        raw_ctr = clicks / impressions if impressions > 0.0 else self._params.prior_ctr
        effective_impressions = impressions * propensity
        prior_clicks = self._params.prior_ctr * self._params.prior_strength
        debiased_ctr = (clicks + prior_clicks) / (effective_impressions + self._params.prior_strength)
        bounded_debiased = min(max(debiased_ctr, 0.0), 1.0)
        return ips_weight, raw_ctr, bounded_debiased

    def compute_ood_distance(self, slot: WorkshopSessionSlot) -> float:
        observed_features = {
            "bm25_lexical": slot.bm25_lexical_score,
            "semantic_cosine": slot.semantic_cosine_score,
            "craft_affinity": slot.craft_affinity_score,
            "unit_price_yuan": slot.unit_price_yuan,
            "duration_minutes": float(slot.duration_minutes),
        }
        squared_sum = 0.0
        dimension_count = 0
        for feat_name, center_val in self._params.feature_center.items():
            if feat_name not in observed_features:
                continue
            scale_val = max(abs(self._params.feature_scale.get(feat_name, 1.0)), 1e-6)
            z_score = (observed_features[feat_name] - center_val) / scale_val
            squared_sum += z_score * z_score
            dimension_count += 1
        if dimension_count == 0:
            return 0.0
        return math.sqrt(squared_sum / float(dimension_count))

    def score_slots(self, slots: Sequence[WorkshopSessionSlot]) -> DebiasScoringReport:
        if not slots:
            empty_diag = CalibrationDiagnostics(
                temperature=self._params.temperature,
                uncalibrated_ece=0.0,
                calibrated_ece=0.0,
                ood_rejected_count=0,
                admitted_count=0,
                below_threshold_count=0,
            )
            return DebiasScoringReport(
                propensity_param_version=self._params.propensity_param_version,
                scored_slots=tuple(),
                ood_rejected_slot_ids=tuple(),
                diagnostics=empty_diag,
                status_code="EMPTY_CANDIDATES",
            )
        ips_stats: dict[str, tuple[float, float, float]] = {}
        for slot in slots:
            ips_stats[slot.slot_id] = self.compute_debiased_ctr(slot)
        signal_extractors = {
            "bm25_lexical": [(slot.slot_id, slot.bm25_lexical_score) for slot in slots],
            "semantic_cosine": [(slot.slot_id, slot.semantic_cosine_score) for slot in slots],
            "craft_affinity": [(slot.slot_id, slot.craft_affinity_score) for slot in slots],
            "debiased_ctr": [(slot.slot_id, ips_stats[slot.slot_id][2]) for slot in slots],
        }
        ranks_by_signal: dict[str, dict[str, int]] = {}
        quantiles_by_signal: dict[str, dict[str, float]] = {}
        for sig_name, pairs in signal_extractors.items():
            sig_ranks, sig_quantiles = _rank_values_descending(pairs)
            ranks_by_signal[sig_name] = sig_ranks
            quantiles_by_signal[sig_name] = sig_quantiles
        weight_total = sum(max(weight, 0.0) for weight in self._params.signal_weights.values())
        norm_weights = {
            sig_name: (max(self._params.signal_weights.get(sig_name, 0.0), 0.0) / weight_total)
            if weight_total > 0.0
            else 0.25
            for sig_name in signal_extractors
        }
        max_rrf_per_slot = 1.0 / float(self._params.rrf_k + 1)
        safe_temp = max(self._params.temperature, 1e-3)
        scored_list: list[DebiasedSlotScore] = []
        ood_rejected_ids: list[str] = []
        admitted_count = 0
        below_threshold_count = 0
        uncalibrated_probs: list[float] = []
        calibrated_probs: list[float] = []
        binary_labels: list[int] = []
        for slot in slots:
            ips_weight, raw_ctr, debiased_ctr = ips_stats[slot.slot_id]
            rrf_raw = 0.0
            quantile_sum = 0.0
            slot_ranks: dict[str, int] = {}
            for sig_name, sig_weight in norm_weights.items():
                sig_rank = ranks_by_signal[sig_name][slot.slot_id]
                sig_quantile = quantiles_by_signal[sig_name][slot.slot_id]
                slot_ranks[sig_name] = sig_rank
                rrf_raw += sig_weight * (1.0 / float(self._params.rrf_k + sig_rank))
                quantile_sum += sig_weight * sig_quantile
            rrf_normalized = rrf_raw / max_rrf_per_slot if max_rrf_per_slot > 0.0 else 0.0
            fused_score = (
                self._params.rrf_weight * rrf_normalized
                + self._params.quantile_weight * quantile_sum
            )
            raw_logit = (fused_score - 0.5) * 4.2 + self._params.logit_bias
            uncalibrated_prob = _stable_sigmoid(raw_logit)
            calibrated_prob = _stable_sigmoid(raw_logit / safe_temp)
            ood_distance = self.compute_ood_distance(slot)
            if ood_distance > self._params.ood_distance_threshold:
                decision_status = "OOD_REJECTED"
                calibrated_prob = min(calibrated_prob, 0.05)
                ood_rejected_ids.append(slot.slot_id)
            elif calibrated_prob >= self._params.admission_prob_threshold:
                decision_status = "ADMITTED"
                admitted_count += 1
            else:
                decision_status = "BELOW_THRESHOLD"
                below_threshold_count += 1
            if decision_status != "OOD_REJECTED":
                uncalibrated_probs.append(uncalibrated_prob)
                calibrated_probs.append(calibrated_prob)
                binary_labels.append(1 if slot.relevance_grade >= 2 else 0)
            scored_list.append(
                DebiasedSlotScore(
                    slot_id=slot.slot_id,
                    workshop_id=slot.workshop_id,
                    craft_category=slot.craft_category,
                    propensity_weight=ips_weight,
                    raw_ctr=raw_ctr,
                    debiased_ctr=debiased_ctr,
                    rrf_fusion_score=rrf_normalized,
                    quantile_fusion_score=quantile_sum,
                    fused_rank_score=fused_score,
                    raw_logit=raw_logit,
                    uncalibrated_prob=uncalibrated_prob,
                    calibrated_prob=calibrated_prob,
                    ood_distance=ood_distance,
                    decision_status=decision_status,
                    signal_ranks=slot_ranks,
                )
            )
        scored_list.sort(
            key=lambda item: (
                1 if item.decision_status == "OOD_REJECTED" else 0,
                -item.fused_rank_score,
                -item.calibrated_prob,
                item.slot_id,
            )
        )
        diagnostics = CalibrationDiagnostics(
            temperature=safe_temp,
            uncalibrated_ece=compute_expected_calibration_error(uncalibrated_probs, binary_labels),
            calibrated_ece=compute_expected_calibration_error(calibrated_probs, binary_labels),
            ood_rejected_count=len(ood_rejected_ids),
            admitted_count=admitted_count,
            below_threshold_count=below_threshold_count,
        )
        return DebiasScoringReport(
            propensity_param_version=self._params.propensity_param_version,
            scored_slots=tuple(scored_list),
            ood_rejected_slot_ids=tuple(sorted(ood_rejected_ids)),
            diagnostics=diagnostics,
            status_code="OK",
        )
