from __future__ import annotations

import unittest

from craft_workshop_rerank.craft_mmr_reranker import (
    CraftMmrRerankerService,
    MmrCandidateInput,
    MmrConfig,
    MmrRerankBatchRequest,
    compute_cosine_similarity,
    evaluate_ranking_quality,
)


def _make_candidate(
    slot_id: str,
    workshop_id: str,
    craft_category: str,
    base_score: float,
    vector: tuple[float, ...],
    calibrated_prob: float = 0.72,
    urgency_score: float = 0.65,
    coldstart_boost: float = 0.0,
    guaranteed_top_rank: int | None = None,
    is_coldstart: bool = False,
    is_ood_rejected: bool = False,
    relevance_grade: int = 2,
) -> MmrCandidateInput:
    return MmrCandidateInput(
        slot_id=slot_id,
        workshop_id=workshop_id,
        workshop_name=f"工坊-{slot_id}",
        craft_category=craft_category,
        base_rank_score=base_score,
        calibrated_prob=calibrated_prob,
        urgency_score=urgency_score,
        coldstart_boost=coldstart_boost,
        guaranteed_top_rank=guaranteed_top_rank,
        is_coldstart=is_coldstart,
        is_ood_rejected=is_ood_rejected,
        feature_vector=vector,
        relevance_grade=relevance_grade,
    )


class TestCraftMmrReranker(unittest.TestCase):
    def setUp(self) -> None:
        self.reranker = CraftMmrRerankerService(
            MmrConfig(
                top_k=6,
                mmr_lambda=0.65,
                category_repeat_penalty=0.22,
                max_per_category_in_top_k=2,
                urgency_weight=0.24,
            )
        )
        self.pool = (
            _make_candidate("SL-W1", "WS-W1", "wood_carving", 0.92, (0.9, 0.2, 0.5, 0.3), relevance_grade=3),
            _make_candidate("SL-W2", "WS-W2", "wood_carving", 0.89, (0.88, 0.22, 0.49, 0.31), relevance_grade=2),
            _make_candidate("SL-W3", "WS-W3", "wood_carving", 0.86, (0.87, 0.21, 0.48, 0.32), relevance_grade=1),
            _make_candidate("SL-D1", "WS-D1", "tie_dye", 0.82, (0.2, 0.92, 0.4, 0.7), is_coldstart=True, coldstart_boost=0.18, guaranteed_top_rank=3, relevance_grade=3),
            _make_candidate("SL-P1", "WS-P1", "pottery", 0.84, (0.35, 0.2, 0.93, 0.55), relevance_grade=3),
            _make_candidate("SL-C1", "WS-C1", "paper_cutting", 0.78, (0.18, 0.42, 0.25, 0.91), relevance_grade=2),
            _make_candidate("SL-L1", "WS-L1", "lacquerware", 0.75, (0.55, 0.62, 0.77, 0.30), relevance_grade=2),
        )

    def test_trap53_batch_with_variable_length_padding_matches_single_inference(self) -> None:
        # TRAP-53: batch=1 逐条重排与混长短动态 Padding 拼批(batch=6)逐项得分误差 < 1e-6 且排序完全一致
        batch_requests = [
            MmrRerankBatchRequest(request_id="REQ-LEN2", candidates=self.pool[:2], top_k=2),
            MmrRerankBatchRequest(request_id="REQ-LEN7", candidates=self.pool, top_k=6),
            MmrRerankBatchRequest(request_id="REQ-LEN4", candidates=self.pool[2:6], top_k=4),
            MmrRerankBatchRequest(request_id="REQ-LEN1", candidates=(self.pool[4],), top_k=1),
            MmrRerankBatchRequest(request_id="REQ-EMPTY", candidates=tuple(), top_k=5),
            MmrRerankBatchRequest(request_id="REQ-LEN5", candidates=self.pool[1:6], top_k=5),
        ]
        single_results = [self.reranker.rerank_single(req) for req in batch_requests]
        batch_results = self.reranker.rerank_batch(batch_requests)
        self.assertEqual(len(single_results), len(batch_results))
        for single_res, batch_res in zip(single_results, batch_results):
            self.assertEqual(single_res.status_code, batch_res.status_code)
            self.assertEqual(
                [item.slot_id for item in single_res.ranked_items],
                [item.slot_id for item in batch_res.ranked_items],
            )
            for single_item, batch_item in zip(single_res.ranked_items, batch_res.ranked_items):
                self.assertLess(abs(single_item.mmr_score - batch_item.mmr_score), 1e-6)
                self.assertLess(abs(single_item.combined_utility - batch_item.combined_utility), 1e-6)

    def test_trap43_empty_candidate_pool_returns_explicit_status_without_zero_division(self) -> None:
        # TRAP-43: 空候选输入不发生 0/0 崩溃，返回 EMPTY_CANDIDATES 与 metric_valid=False
        req = MmrRerankBatchRequest(request_id="REQ-ZERO", candidates=tuple(), top_k=5)
        result = self.reranker.rerank_single(req)
        self.assertEqual(result.status_code, "EMPTY_CANDIDATES")
        self.assertEqual(len(result.ranked_items), 0)
        self.assertIsNotNone(result.quality_metrics)
        assert result.quality_metrics is not None
        self.assertEqual(result.quality_metrics.status_code, "EMPTY_CANDIDATES")
        self.assertFalse(result.quality_metrics.metric_valid)
        self.assertEqual(result.quality_metrics.empty_query_count, 1)
        self.assertEqual(result.quality_metrics.ndcg_at_k, 0.0)

    def test_trap43_all_negative_relevance_bucket_returns_no_positive_status(self) -> None:
        # TRAP-43: 全负样本桶不返回虚高指标，也不除零崩溃，明确标记 NO_POSITIVE_RELEVANCE
        neg_candidates = (
            _make_candidate("SL-N1", "WS-N1", "wood_carving", 0.80, (0.9, 0.1, 0.2, 0.1), relevance_grade=0),
            _make_candidate("SL-N2", "WS-N2", "tie_dye", 0.75, (0.1, 0.9, 0.2, 0.1), relevance_grade=1),
            _make_candidate("SL-N3", "WS-N3", "pottery", 0.70, (0.2, 0.1, 0.9, 0.1), relevance_grade=0),
        )
        result = self.reranker.rerank_single(MmrRerankBatchRequest("REQ-ALL-NEG", neg_candidates, top_k=3))
        self.assertEqual(result.status_code, "OK")
        assert result.quality_metrics is not None
        self.assertEqual(result.quality_metrics.status_code, "NO_POSITIVE_RELEVANCE")
        self.assertFalse(result.quality_metrics.metric_valid)
        self.assertEqual(result.quality_metrics.positive_candidate_count, 0)
        self.assertEqual(result.quality_metrics.pr_auc, 0.0)
        self.assertEqual(result.quality_metrics.f1_at_k, 0.0)

    def test_mmr_diversity_disperses_wood_carving_cluster_and_covers_categories(self) -> None:
        result = self.reranker.rerank_single(MmrRerankBatchRequest("REQ-DIV", self.pool, top_k=5))
        self.assertEqual(result.status_code, "OK")
        top3_categories = [item.craft_category for item in result.ranked_items[:3]]
        self.assertEqual(len(set(top3_categories)), 3)
        self.assertLessEqual(result.category_counts.get("wood_carving", 0), 2)

    def test_coldstart_guaranteed_top_rank_pins_slot_into_top_positions(self) -> None:
        low_score_cold = _make_candidate(
            "SL-COLD-PIN",
            "WS-COLD-PIN",
            "cloisonne",
            0.35,
            (0.6, 0.3, 0.8, 0.7),
            calibrated_prob=0.45,
            urgency_score=0.40,
            coldstart_boost=0.05,
            guaranteed_top_rank=2,
            is_coldstart=True,
            relevance_grade=2,
        )
        result = self.reranker.rerank_single(
            MmrRerankBatchRequest("REQ-PIN", self.pool + (low_score_cold,), top_k=5)
        )
        rank_by_id = {item.slot_id: item.rank for item in result.ranked_items}
        self.assertIn("SL-COLD-PIN", rank_by_id)
        self.assertLessEqual(rank_by_id["SL-COLD-PIN"], 2)

    def test_ood_rejected_candidates_are_excluded_from_ranked_output(self) -> None:
        ood_item = _make_candidate(
            "SL-OOD-BAD",
            "WS-OOD",
            "lacquerware",
            0.99,
            (0.99, 0.99, 0.0, 0.0),
            is_ood_rejected=True,
        )
        result = self.reranker.rerank_single(
            MmrRerankBatchRequest("REQ-OOD", self.pool + (ood_item,), top_k=6)
        )
        self.assertIn("SL-OOD-BAD", result.excluded_ood_ids)
        self.assertNotIn("SL-OOD-BAD", {item.slot_id for item in result.ranked_items})

    def test_cosine_similarity_and_quality_metrics_on_valid_ranking(self) -> None:
        self.assertAlmostEqual(compute_cosine_similarity((1.0, 0.0), (1.0, 0.0)), 1.0, places=6)
        self.assertAlmostEqual(compute_cosine_similarity((0.0, 0.0), (1.0, 2.0)), 0.0, places=6)
        result = self.reranker.rerank_single(MmrRerankBatchRequest("REQ-METRIC", self.pool, top_k=5))
        metrics = evaluate_ranking_quality(result.ranked_items, self.pool)
        self.assertTrue(metrics.metric_valid)
        self.assertGreater(metrics.ndcg_at_k, 0.5)
        self.assertGreater(metrics.pr_auc, 0.5)


if __name__ == "__main__":
    unittest.main()
