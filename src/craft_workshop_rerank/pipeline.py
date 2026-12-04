from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import uuid

from .artisan_debias_scorer import ArtisanDebiasScorerService, DebiasScoringReport
from .calibration_release_gate import BoardVersionPin, CalibrationReleaseGateService
from .coldstart_floor_ctl import (
    ColdStartDecisionReport,
    ColdStartFloorControlService,
    ColdStartFloorRule,
)
from .config_loader import RuntimeConfigBundle
from .countdown_urgency import CountdownUrgencyService, UrgencyBatchReport
from .craft_mmr_reranker import (
    CraftMmrRerankerService,
    MmrCandidateInput,
    MmrRerankBatchRequest,
    MmrRerankResult,
)
from .exposure_budget_book import ExposureBudgetBookReport, ExposureBudgetBookService
from .session_slot_loader import SessionSlotLoaderService, SlotLoadReport
from .workshop_rank_audit import RankAuditEntry, WorkshopRankAuditService


@dataclass(frozen=True)
class PipelineExecutionOutput:
    load_report: SlotLoadReport
    debias_report: DebiasScoringReport
    coldstart_report: ColdStartDecisionReport
    urgency_report: UrgencyBatchReport
    rerank_result: MmrRerankResult
    budget_report: ExposureBudgetBookReport
    audit_entry: RankAuditEntry
    calibration_pin: BoardVersionPin | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.audit_entry.run_id,
            "district_zone": self.load_report.district_zone,
            "policy_version": self.audit_entry.policy_version,
            "policy_hash": self.audit_entry.policy_hash,
            "coldstart_rule_version": self.audit_entry.coldstart_rule_version,
            "propensity_param_version": self.audit_entry.propensity_param_version,
            "board_id": self.audit_entry.board_id,
            "calibration_pin": self.calibration_pin.to_dict() if self.calibration_pin else None,
            "effective_calibration_version": (
                self.calibration_pin.effective_version if self.calibration_pin else None
            ),
            "load_summary": {
                "status_code": self.load_report.status_code,
                "total_received": self.load_report.total_received,
                "valid_count": len(self.load_report.valid_slots),
                "quarantined_count": len(self.load_report.quarantined_records),
                "overlap_conflict_count": len(self.load_report.overlap_conflicts),
                "quarantined_records": [rec.to_dict() for rec in self.load_report.quarantined_records],
                "overlap_conflicts": [conflict.to_dict() for conflict in self.load_report.overlap_conflicts],
            },
            "debias_summary": {
                "status_code": self.debias_report.status_code,
                "propensity_param_version": self.debias_report.propensity_param_version,
                "ood_rejected_slot_ids": list(self.debias_report.ood_rejected_slot_ids),
                "diagnostics": self.debias_report.diagnostics.to_dict(),
            },
            "coldstart_summary": self.coldstart_report.to_dict(),
            "urgency_summary": {
                "status_code": self.urgency_report.status_code,
                "logsumexp_value": round(self.urgency_report.logsumexp_value, 6),
                "softmax_sum": round(self.urgency_report.softmax_sum, 8),
            },
            "rerank_result": self.rerank_result.to_dict(),
            "budget_report": self.budget_report.to_dict(),
            "audit_record": self.audit_entry.to_summary_dict(),
        }


class CraftWorkshopRerankPipeline:
    def __init__(
        self,
        config: RuntimeConfigBundle,
        db_path: str | Path,
        snapshot_dir: str | Path,
        calibration_gate: CalibrationReleaseGateService | None = None,
    ) -> None:
        self._config = config
        self._loader = SessionSlotLoaderService(
            allowed_categories=config.allowed_craft_categories,
            quarantine_overlapping_versions=True,
        )
        self._debias_scorer = ArtisanDebiasScorerService(config.propensity_params)
        self._coldstart_ctl = ColdStartFloorControlService(
            rule_version=config.coldstart_rule_version,
            rules=config.default_coldstart_rules,
            open_days_threshold=config.coldstart_open_days_threshold,
            impressions_threshold=config.coldstart_impressions_threshold,
        )
        self._urgency_service = CountdownUrgencyService(config.urgency_config)
        self._mmr_reranker = CraftMmrRerankerService(config.mmr_config)
        self._budget_book = ExposureBudgetBookService(config.default_total_exposure_slots)
        self._audit_service = WorkshopRankAuditService(db_path=db_path, snapshot_dir=snapshot_dir)
        self._calibration_gate = calibration_gate

    @property
    def calibration_gate(self) -> CalibrationReleaseGateService | None:
        return self._calibration_gate

    @property
    def config(self) -> RuntimeConfigBundle:
        return self._config

    @property
    def loader(self) -> SessionSlotLoaderService:
        return self._loader

    @property
    def debias_scorer(self) -> ArtisanDebiasScorerService:
        return self._debias_scorer

    @property
    def coldstart_ctl(self) -> ColdStartFloorControlService:
        return self._coldstart_ctl

    @property
    def urgency_service(self) -> CountdownUrgencyService:
        return self._urgency_service

    @property
    def mmr_reranker(self) -> CraftMmrRerankerService:
        return self._mmr_reranker

    @property
    def budget_book(self) -> ExposureBudgetBookService:
        return self._budget_book

    @property
    def audit_service(self) -> WorkshopRankAuditService:
        return self._audit_service

    def execute(
        self,
        slot_payload: dict[str, Any],
        custom_rules: Sequence[ColdStartFloorRule] | None = None,
        custom_rule_version: str | None = None,
        top_k: int | None = None,
        total_exposure_budget: int | None = None,
        run_id: str | None = None,
        board_id: str | None = None,
    ) -> PipelineExecutionOutput:
        load_report = self._loader.load_slots(slot_payload)
        valid_slots = load_report.valid_slots
        # 出榜钉版（TRAP-62）：同一次出榜（同一 run_id 作为 pin_key）的名次、
        # 展位与审计记录必须共用同一版校准；未接入发布闸时沿用配置基线版本。
        calibration_pin: BoardVersionPin | None = None
        if board_id is not None:
            if self._calibration_gate is None:
                raise ValueError(
                    "board_id supplied but pipeline has no calibration release gate configured"
                )
            pin_key = run_id or f"PIN-{uuid.uuid4().hex[:12]}"
            calibration_pin = self._calibration_gate.pin_board_version(
                board_id=board_id,
                pin_key=pin_key,
            )
            active_scorer = self._calibration_gate.build_scorer_for_pin(calibration_pin)
            effective_propensity_version = calibration_pin.effective_version
        else:
            active_scorer = self._debias_scorer
            effective_propensity_version = self._config.propensity_params.propensity_param_version
        debias_report = active_scorer.score_slots(valid_slots)
        active_coldstart_ctl = self._coldstart_ctl
        if custom_rules is not None:
            active_coldstart_ctl = ColdStartFloorControlService(
                rule_version=custom_rule_version or self._config.coldstart_rule_version,
                rules=custom_rules,
                open_days_threshold=self._config.coldstart_open_days_threshold,
                impressions_threshold=self._config.coldstart_impressions_threshold,
            )
        coldstart_report = active_coldstart_ctl.evaluate_pool(valid_slots)
        urgency_report = self._urgency_service.score_slots(valid_slots)
        debias_by_id = {entry.slot_id: entry for entry in debias_report.scored_slots}
        coldstart_by_id = coldstart_report.allocation_map()
        urgency_by_id = urgency_report.score_map()
        mmr_candidates: list[MmrCandidateInput] = []
        for slot in valid_slots:
            debias_item = debias_by_id[slot.slot_id]
            cs_item = coldstart_by_id[slot.slot_id]
            urg_item = urgency_by_id[slot.slot_id]
            mmr_candidates.append(
                MmrCandidateInput(
                    slot_id=slot.slot_id,
                    workshop_id=slot.workshop_id,
                    workshop_name=slot.workshop_name,
                    craft_category=slot.craft_category,
                    base_rank_score=debias_item.fused_rank_score,
                    calibrated_prob=debias_item.calibrated_prob,
                    urgency_score=urg_item.normalized_urgency,
                    coldstart_boost=cs_item.score_boost,
                    guaranteed_top_rank=cs_item.guaranteed_top_rank,
                    is_coldstart=cs_item.is_coldstart,
                    is_ood_rejected=(debias_item.decision_status == "OOD_REJECTED"),
                    feature_vector=slot.feature_vector,
                    relevance_grade=slot.relevance_grade,
                )
            )
        effective_top_k = top_k if top_k is not None else self._config.mmr_config.top_k
        rerank_req = MmrRerankBatchRequest(
            request_id=run_id or f"REQ-{load_report.district_zone}",
            candidates=tuple(mmr_candidates),
            top_k=effective_top_k,
        )
        rerank_result = self._mmr_reranker.rerank_single(rerank_req)
        coldstart_floor_map = {
            alloc.slot_id: alloc.min_exposure_floor
            for alloc in coldstart_report.allocations
        }
        budget_report = self._budget_book.allocate_for_ranked_slots(
            ranked_items=rerank_result.ranked_items,
            coldstart_floors=coldstart_floor_map,
            total_budget=total_exposure_budget,
            plan_id=f"EXP-{load_report.district_zone}",
        )
        audit_entry = self._audit_service.record_rerank_run(
            district_zone=load_report.district_zone,
            policy_version=self._config.policy_version,
            policy_hash=self._config.policy_hash,
            coldstart_rule_version=active_coldstart_ctl.rule_version,
            propensity_param_version=effective_propensity_version,
            input_payload=slot_payload,
            valid_slot_count=len(valid_slots),
            quarantined_count=len(load_report.quarantined_records),
            overlap_conflict_count=len(load_report.overlap_conflicts),
            rerank_result=rerank_result,
            budget_report=budget_report,
            run_id=run_id,
            calibration_pin=calibration_pin,
        )
        return PipelineExecutionOutput(
            load_report=load_report,
            debias_report=debias_report,
            coldstart_report=coldstart_report,
            urgency_report=urgency_report,
            rerank_result=rerank_result,
            budget_report=budget_report,
            audit_entry=audit_entry,
            calibration_pin=calibration_pin,
        )
