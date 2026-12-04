from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PropensityCalibrationParams:
    propensity_param_version: str
    position_decay_gamma: float
    min_propensity_floor: float
    prior_ctr: float
    prior_strength: float
    rrf_k: int
    rrf_weight: float
    quantile_weight: float
    signal_weights: dict[str, float]
    temperature: float
    logit_bias: float
    admission_prob_threshold: float
    ood_distance_threshold: float
    feature_center: dict[str, float]
    feature_scale: dict[str, float]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "PropensityCalibrationParams":
        return cls(
            propensity_param_version=str(payload["propensity_param_version"]),
            position_decay_gamma=float(payload["position_decay_gamma"]),
            min_propensity_floor=float(payload["min_propensity_floor"]),
            prior_ctr=float(payload["prior_ctr"]),
            prior_strength=float(payload["prior_strength"]),
            rrf_k=int(payload["rrf_k"]),
            rrf_weight=float(payload["rrf_weight"]),
            quantile_weight=float(payload["quantile_weight"]),
            signal_weights={str(key): float(val) for key, val in payload["signal_weights"].items()},
            temperature=float(payload["temperature"]),
            logit_bias=float(payload["logit_bias"]),
            admission_prob_threshold=float(payload["admission_prob_threshold"]),
            ood_distance_threshold=float(payload["ood_distance_threshold"]),
            feature_center={str(key): float(val) for key, val in payload["feature_center"].items()},
            feature_scale={str(key): float(val) for key, val in payload["feature_scale"].items()},
        )


@dataclass(frozen=True)
class DebiasedSlotScore:
    slot_id: str
    workshop_id: str
    craft_category: str
    propensity_weight: float
    raw_ctr: float
    debiased_ctr: float
    rrf_fusion_score: float
    quantile_fusion_score: float
    fused_rank_score: float
    raw_logit: float
    uncalibrated_prob: float
    calibrated_prob: float
    ood_distance: float
    decision_status: str
    signal_ranks: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "workshop_id": self.workshop_id,
            "craft_category": self.craft_category,
            "propensity_weight": round(self.propensity_weight, 6),
            "raw_ctr": round(self.raw_ctr, 6),
            "debiased_ctr": round(self.debiased_ctr, 6),
            "rrf_fusion_score": round(self.rrf_fusion_score, 6),
            "quantile_fusion_score": round(self.quantile_fusion_score, 6),
            "fused_rank_score": round(self.fused_rank_score, 6),
            "raw_logit": round(self.raw_logit, 6),
            "uncalibrated_prob": round(self.uncalibrated_prob, 6),
            "calibrated_prob": round(self.calibrated_prob, 6),
            "ood_distance": round(self.ood_distance, 6),
            "decision_status": self.decision_status,
            "signal_ranks": dict(self.signal_ranks),
        }


@dataclass(frozen=True)
class CalibrationDiagnostics:
    temperature: float
    uncalibrated_ece: float
    calibrated_ece: float
    ood_rejected_count: int
    admitted_count: int
    below_threshold_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": round(self.temperature, 6),
            "uncalibrated_ece": round(self.uncalibrated_ece, 6),
            "calibrated_ece": round(self.calibrated_ece, 6),
            "ood_rejected_count": self.ood_rejected_count,
            "admitted_count": self.admitted_count,
            "below_threshold_count": self.below_threshold_count,
        }


@dataclass(frozen=True)
class DebiasScoringReport:
    propensity_param_version: str
    scored_slots: tuple[DebiasedSlotScore, ...]
    ood_rejected_slot_ids: tuple[str, ...]
    diagnostics: CalibrationDiagnostics
    status_code: str = "OK"

    def to_dict(self) -> dict[str, Any]:
        return {
            "propensity_param_version": self.propensity_param_version,
            "status_code": self.status_code,
            "scored_count": len(self.scored_slots),
            "ood_rejected_slot_ids": list(self.ood_rejected_slot_ids),
            "diagnostics": self.diagnostics.to_dict(),
            "scored_slots": [item.to_dict() for item in self.scored_slots],
        }
