from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MmrConfig:
    top_k: int = 10
    mmr_lambda: float = 0.68
    category_repeat_penalty: float = 0.22
    max_per_category_in_top_k: int = 3
    urgency_weight: float = 0.24

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "MmrConfig":
        return cls(
            top_k=int(payload.get("top_k", 10)),
            mmr_lambda=float(payload.get("mmr_lambda", 0.68)),
            category_repeat_penalty=float(payload.get("category_repeat_penalty", 0.22)),
            max_per_category_in_top_k=int(payload.get("max_per_category_in_top_k", 3)),
            urgency_weight=float(payload.get("urgency_weight", 0.24)),
        )


@dataclass(frozen=True)
class MmrCandidateInput:
    slot_id: str
    workshop_id: str
    workshop_name: str
    craft_category: str
    base_rank_score: float
    calibrated_prob: float
    urgency_score: float
    coldstart_boost: float
    guaranteed_top_rank: int | None
    is_coldstart: bool
    is_ood_rejected: bool
    feature_vector: tuple[float, ...]
    relevance_grade: int = 0
    is_padding: bool = False


@dataclass(frozen=True)
class MmrRerankBatchRequest:
    request_id: str
    candidates: tuple[MmrCandidateInput, ...]
    top_k: int | None = None


@dataclass(frozen=True)
class RankedSlotItem:
    rank: int
    slot_id: str
    workshop_id: str
    workshop_name: str
    craft_category: str
    combined_utility: float
    mmr_score: float
    max_redundancy: float
    is_coldstart: bool
    coldstart_floor_pinned: bool
    calibrated_prob: float
    urgency_score: float
    relevance_grade: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "slot_id": self.slot_id,
            "workshop_id": self.workshop_id,
            "workshop_name": self.workshop_name,
            "craft_category": self.craft_category,
            "combined_utility": round(self.combined_utility, 6),
            "mmr_score": round(self.mmr_score, 6),
            "max_redundancy": round(self.max_redundancy, 6),
            "is_coldstart": self.is_coldstart,
            "coldstart_floor_pinned": self.coldstart_floor_pinned,
            "calibrated_prob": round(self.calibrated_prob, 6),
            "urgency_score": round(self.urgency_score, 6),
            "relevance_grade": self.relevance_grade,
        }


@dataclass(frozen=True)
class RankingQualityMetrics:
    status_code: str
    metric_valid: bool
    empty_query_count: int
    positive_candidate_count: int
    ndcg_at_k: float
    precision_at_k: float
    recall_at_k: float
    f1_at_k: float
    pr_auc: float
    category_coverage: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "status_code": self.status_code,
            "metric_valid": self.metric_valid,
            "empty_query_count": self.empty_query_count,
            "positive_candidate_count": self.positive_candidate_count,
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "precision_at_k": round(self.precision_at_k, 6),
            "recall_at_k": round(self.recall_at_k, 6),
            "f1_at_k": round(self.f1_at_k, 6),
            "pr_auc": round(self.pr_auc, 6),
            "category_coverage": round(self.category_coverage, 6),
        }


@dataclass(frozen=True)
class MmrRerankResult:
    request_id: str
    status_code: str
    ranked_items: tuple[RankedSlotItem, ...] = field(default_factory=tuple)
    excluded_ood_ids: tuple[str, ...] = field(default_factory=tuple)
    quality_metrics: RankingQualityMetrics | None = None
    category_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "status_code": self.status_code,
            "ranked_count": len(self.ranked_items),
            "excluded_ood_ids": list(self.excluded_ood_ids),
            "category_counts": dict(self.category_counts),
            "quality_metrics": self.quality_metrics.to_dict() if self.quality_metrics else None,
            "ranked_items": [item.to_dict() for item in self.ranked_items],
        }
