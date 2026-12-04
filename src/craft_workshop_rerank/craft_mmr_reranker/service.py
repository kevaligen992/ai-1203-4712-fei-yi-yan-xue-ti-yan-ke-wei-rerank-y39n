from __future__ import annotations

import math
from typing import Sequence

from .contracts import (
    MmrCandidateInput,
    MmrConfig,
    MmrRerankBatchRequest,
    MmrRerankResult,
    RankedSlotItem,
    RankingQualityMetrics,
)


def compute_cosine_similarity(
    left_vec: Sequence[float],
    right_vec: Sequence[float],
) -> float:
    shared_len = min(len(left_vec), len(right_vec))
    if shared_len == 0:
        return 0.0
    dot_prod = 0.0
    left_norm_sq = 0.0
    right_norm_sq = 0.0
    for idx in range(shared_len):
        left_val = float(left_vec[idx])
        right_val = float(right_vec[idx])
        dot_prod += left_val * right_val
        left_norm_sq += left_val * left_val
        right_norm_sq += right_val * right_val
    if left_norm_sq <= 1e-12 or right_norm_sq <= 1e-12:
        return 0.0
    cosine = dot_prod / math.sqrt(left_norm_sq * right_norm_sq)
    return min(max(cosine, -1.0), 1.0)


def evaluate_ranking_quality(
    ranked_items: Sequence[RankedSlotItem],
    all_eligible_candidates: Sequence[MmrCandidateInput],
    positive_grade_threshold: int = 2,
) -> RankingQualityMetrics:
    if not all_eligible_candidates or not ranked_items:
        return RankingQualityMetrics(
            status_code="EMPTY_CANDIDATES",
            metric_valid=False,
            empty_query_count=1,
            positive_candidate_count=0,
            ndcg_at_k=0.0,
            precision_at_k=0.0,
            recall_at_k=0.0,
            f1_at_k=0.0,
            pr_auc=0.0,
            category_coverage=0.0,
        )
    unique_pool_categories = {cand.craft_category for cand in all_eligible_candidates}
    ranked_categories = {item.craft_category for item in ranked_items}
    category_coverage = (
        len(ranked_categories) / float(len(unique_pool_categories))
        if unique_pool_categories
        else 0.0
    )
    positive_pool = [
        cand for cand in all_eligible_candidates if cand.relevance_grade >= positive_grade_threshold
    ]
    positive_count = len(positive_pool)
    if positive_count == 0:
        return RankingQualityMetrics(
            status_code="NO_POSITIVE_RELEVANCE",
            metric_valid=False,
            empty_query_count=1,
            positive_candidate_count=0,
            ndcg_at_k=0.0,
            precision_at_k=0.0,
            recall_at_k=0.0,
            f1_at_k=0.0,
            pr_auc=0.0,
            category_coverage=category_coverage,
        )
    top_k_len = len(ranked_items)
    dcg = 0.0
    hits_so_far = 0
    precision_sum_at_hits = 0.0
    for pos_idx, item in enumerate(ranked_items, start=1):
        gain = (2.0 ** max(item.relevance_grade, 0)) - 1.0
        dcg += gain / math.log2(pos_idx + 1.0)
        if item.relevance_grade >= positive_grade_threshold:
            hits_so_far += 1
            precision_sum_at_hits += hits_so_far / float(pos_idx)
    ideal_grades = sorted(
        (max(cand.relevance_grade, 0) for cand in all_eligible_candidates),
        reverse=True,
    )[:top_k_len]
    idcg = sum(((2.0 ** grade) - 1.0) / math.log2(pos_idx + 1.0) for pos_idx, grade in enumerate(ideal_grades, start=1))
    ndcg = dcg / idcg if idcg > 0.0 else 0.0
    precision = hits_so_far / float(top_k_len)
    recall = hits_so_far / float(positive_count)
    f1_score = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    pr_auc = precision_sum_at_hits / float(positive_count)
    return RankingQualityMetrics(
        status_code="OK",
        metric_valid=True,
        empty_query_count=0,
        positive_candidate_count=positive_count,
        ndcg_at_k=ndcg,
        precision_at_k=precision,
        recall_at_k=recall,
        f1_at_k=f1_score,
        pr_auc=pr_auc,
        category_coverage=category_coverage,
    )


def _make_padding_candidate(pad_index: int) -> MmrCandidateInput:
    return MmrCandidateInput(
        slot_id=f"__PAD_{pad_index}__",
        workshop_id="__PAD__",
        workshop_name="",
        craft_category="__PAD__",
        base_rank_score=-1e9,
        calibrated_prob=0.0,
        urgency_score=0.0,
        coldstart_boost=0.0,
        guaranteed_top_rank=None,
        is_coldstart=False,
        is_ood_rejected=True,
        feature_vector=(0.0, 0.0, 0.0, 0.0),
        relevance_grade=0,
        is_padding=True,
    )


class CraftMmrRerankerService:
    def __init__(self, config: MmrConfig | None = None) -> None:
        self._config = config or MmrConfig()
        if not (0.0 <= self._config.mmr_lambda <= 1.0):
            raise ValueError("mmr_lambda must lie within [0.0, 1.0]")
        if self._config.top_k < 1:
            raise ValueError("top_k must be >= 1")

    @property
    def config(self) -> MmrConfig:
        return self._config

    def _compute_combined_utility(self, candidate: MmrCandidateInput) -> float:
        base_part = (1.0 - self._config.urgency_weight) * (
            0.65 * candidate.base_rank_score + 0.35 * candidate.calibrated_prob
        )
        urgency_part = self._config.urgency_weight * candidate.urgency_score
        return base_part + urgency_part + candidate.coldstart_boost

    def _pair_redundancy(
        self,
        candidate: MmrCandidateInput,
        selected_item: MmrCandidateInput,
    ) -> float:
        vec_sim = max(0.0, compute_cosine_similarity(candidate.feature_vector, selected_item.feature_vector))
        category_bonus = 0.45 if candidate.craft_category == selected_item.craft_category else 0.0
        workshop_bonus = 0.30 if candidate.workshop_id == selected_item.workshop_id else 0.0
        return min(1.0, 0.55 * vec_sim + category_bonus + workshop_bonus)

    def _rerank_masked_row(
        self,
        request_id: str,
        padded_row: Sequence[MmrCandidateInput],
        valid_mask: Sequence[bool],
        top_k: int,
    ) -> MmrRerankResult:
        eligible: list[MmrCandidateInput] = []
        excluded_ood: list[str] = []
        for candidate, is_valid in zip(padded_row, valid_mask):
            if not is_valid or candidate.is_padding:
                continue
            if candidate.is_ood_rejected:
                excluded_ood.append(candidate.slot_id)
                continue
            eligible.append(candidate)
        if not eligible:
            metrics = evaluate_ranking_quality([], [])
            return MmrRerankResult(
                request_id=request_id,
                status_code="EMPTY_CANDIDATES",
                ranked_items=tuple(),
                excluded_ood_ids=tuple(sorted(excluded_ood)),
                quality_metrics=metrics,
                category_counts={},
            )
        utilities = {cand.slot_id: self._compute_combined_utility(cand) for cand in eligible}
        remaining = sorted(eligible, key=lambda cand: (-utilities[cand.slot_id], cand.slot_id))
        selected_candidates: list[MmrCandidateInput] = []
        ranked_items: list[RankedSlotItem] = []
        category_counts: dict[str, int] = {}
        target_count = min(top_k, len(remaining))
        for rank_pos in range(1, target_count + 1):
            urgent_floor_pool = [
                cand
                for cand in remaining
                if cand.guaranteed_top_rank is not None and rank_pos >= cand.guaranteed_top_rank
            ]
            best_cand: MmrCandidateInput | None = None
            best_mmr = -float("inf")
            best_redundancy = 0.0
            pinned_flag = False
            candidate_pool = urgent_floor_pool if urgent_floor_pool else remaining
            if urgent_floor_pool:
                pinned_flag = True
            for cand in candidate_pool:
                cat_used = category_counts.get(cand.craft_category, 0)
                if not pinned_flag and cat_used >= self._config.max_per_category_in_top_k:
                    has_alternative = any(
                        category_counts.get(other.craft_category, 0) < self._config.max_per_category_in_top_k
                        for other in candidate_pool
                    )
                    if has_alternative:
                        continue
                max_sim = 0.0
                for chosen in selected_candidates:
                    sim_val = self._pair_redundancy(cand, chosen)
                    if sim_val > max_sim:
                        max_sim = sim_val
                repeat_pen = self._config.category_repeat_penalty * float(cat_used)
                mmr_val = (
                    self._config.mmr_lambda * utilities[cand.slot_id]
                    - (1.0 - self._config.mmr_lambda) * max_sim
                    - repeat_pen
                )
                if (
                    best_cand is None
                    or mmr_val > best_mmr + 1e-12
                    or (abs(mmr_val - best_mmr) <= 1e-12 and cand.slot_id < best_cand.slot_id)
                ):
                    best_cand = cand
                    best_mmr = mmr_val
                    best_redundancy = max_sim
            if best_cand is None:
                break
            remaining = [cand for cand in remaining if cand.slot_id != best_cand.slot_id]
            selected_candidates.append(best_cand)
            category_counts[best_cand.craft_category] = category_counts.get(best_cand.craft_category, 0) + 1
            ranked_items.append(
                RankedSlotItem(
                    rank=rank_pos,
                    slot_id=best_cand.slot_id,
                    workshop_id=best_cand.workshop_id,
                    workshop_name=best_cand.workshop_name,
                    craft_category=best_cand.craft_category,
                    combined_utility=utilities[best_cand.slot_id],
                    mmr_score=best_mmr,
                    max_redundancy=best_redundancy,
                    is_coldstart=best_cand.is_coldstart,
                    coldstart_floor_pinned=pinned_flag,
                    calibrated_prob=best_cand.calibrated_prob,
                    urgency_score=best_cand.urgency_score,
                    relevance_grade=best_cand.relevance_grade,
                )
            )
        metrics = evaluate_ranking_quality(ranked_items, eligible)
        return MmrRerankResult(
            request_id=request_id,
            status_code="OK",
            ranked_items=tuple(ranked_items),
            excluded_ood_ids=tuple(sorted(excluded_ood)),
            quality_metrics=metrics,
            category_counts=category_counts,
        )

    def rerank_single(self, request: MmrRerankBatchRequest) -> MmrRerankResult:
        effective_top_k = request.top_k if request.top_k is not None else self._config.top_k
        valid_mask = [not cand.is_padding for cand in request.candidates]
        return self._rerank_masked_row(
            request_id=request.request_id,
            padded_row=request.candidates,
            valid_mask=valid_mask,
            top_k=effective_top_k,
        )

    def rerank_batch(
        self,
        requests: Sequence[MmrRerankBatchRequest],
    ) -> list[MmrRerankResult]:
        if not requests:
            return []
        max_len = max((len(req.candidates) for req in requests), default=0)
        padded_matrix: list[list[MmrCandidateInput]] = []
        mask_matrix: list[list[bool]] = []
        for req in requests:
            row: list[MmrCandidateInput] = list(req.candidates)
            mask: list[bool] = [not cand.is_padding for cand in req.candidates]
            pad_needed = max_len - len(row)
            for pad_idx in range(pad_needed):
                row.append(_make_padding_candidate(pad_idx))
                mask.append(False)
            padded_matrix.append(row)
            mask_matrix.append(mask)
        outputs: list[MmrRerankResult] = []
        for req, padded_row, valid_mask in zip(requests, padded_matrix, mask_matrix):
            effective_top_k = req.top_k if req.top_k is not None else self._config.top_k
            outputs.append(
                self._rerank_masked_row(
                    request_id=req.request_id,
                    padded_row=padded_row,
                    valid_mask=valid_mask,
                    top_k=effective_top_k,
                )
            )
        return outputs
