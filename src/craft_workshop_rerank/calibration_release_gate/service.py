from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import uuid
from typing import Any, Sequence

from ..artisan_debias_scorer import (
    ArtisanDebiasScorerService,
    PropensityCalibrationParams,
    compute_expected_calibration_error,
    fit_temperature_scaling,
)
from .contracts import (
    AcceptanceVerdict,
    BoardVersionPin,
    CalibrationCandidate,
    ClickSample,
    ReleaseDecision,
    ReleaseGateState,
    VersionCoverageDecision,
    ZoneAcceptanceStats,
    gate_digest,
)


def atomic_write_json(target_path: Path, payload: dict[str, Any]) -> Path:
    """同目录临时文件 + fsync + os.replace 的原子 JSON 落盘。"""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{target_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp_path = target_path.parent / tmp_name
    serialized = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return target_path


class CalibrationReleaseGateError(ValueError):
    """发布闸业务错误（样本泄漏、结论失效、状态不一致等）。"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class CalibrationReleaseGateService:
    """点击率校准发布闸。

    职责：
    1. 拟合 / 验收两群样本在工坊维度物理隔离（TRAP-60）；
    2. 样本撤回与发布并发时，绑定样本摘要的验收结论失效即拒绝放行（TRAP-61）；
    3. 出榜时钉选同一版校准，名次 / 展位 / 审计记录版本一致（TRAP-62）；
    4. 按榜逐片区裁决覆盖范围，冷门片区样本不足时整榜回退旧版（TRAP-63）。
    """

    def __init__(
        self,
        state_path: str | Path,
        board_registry: dict[str, Sequence[str]],
        baseline_params: PropensityCalibrationParams,
        min_zone_samples: int = 8,
        min_ece_improvement: float = 0.02,
        ece_num_bins: int = 5,
    ) -> None:
        self._state_path = Path(state_path)
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        self._board_registry = {
            str(board_id): tuple(str(zone) for zone in zones)
            for board_id, zones in board_registry.items()
        }
        self._baseline_params = baseline_params
        self._min_zone_samples = int(min_zone_samples)
        self._min_ece_improvement = float(min_ece_improvement)
        self._ece_num_bins = int(ece_num_bins)
        self._lock = threading.RLock()
        self._state = self._load_state()

    # ------------------------------------------------------------------ state
    def _load_state(self) -> ReleaseGateState:
        if self._state_path.is_file():
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
            return ReleaseGateState.from_dict(payload)
        state = ReleaseGateState(
            active_version=self._baseline_params.propensity_param_version,
            min_zone_samples=self._min_zone_samples,
            min_ece_improvement=self._min_ece_improvement,
        )
        self._persist(state)
        return state

    def _persist(self, state: ReleaseGateState) -> None:
        atomic_write_json(self._state_path, state.to_dict())

    @property
    def state(self) -> ReleaseGateState:
        return self._state

    @property
    def baseline_params(self) -> PropensityCalibrationParams:
        return self._baseline_params

    def snapshot_state(self) -> dict[str, Any]:
        with self._lock:
            return self._state.to_dict()

    # ---------------------------------------------------------------- samples
    def _check_board_known(self, board_id: str) -> None:
        if board_id not in self._board_registry:
            raise CalibrationReleaseGateError(
                f"unknown board_id {board_id!r}; registered boards: {sorted(self._board_registry)}"
            )

    def _check_zone_known(self, board_id: str, zone_id: str) -> None:
        if zone_id not in self._board_registry[board_id]:
            raise CalibrationReleaseGateError(
                f"zone {zone_id!r} does not belong to board {board_id!r}; "
                f"registered zones: {list(self._board_registry[board_id])}"
            )

    def ingest_samples(self, samples: Sequence[ClickSample | dict[str, Any]]) -> dict[str, Any]:
        parsed = [
            item if isinstance(item, ClickSample) else ClickSample.from_dict(item)
            for item in samples
        ]
        with self._lock:
            existing = list(self._state.samples)
            known_ids = {item.sample_id for item in existing}
            added: list[str] = []
            for sample in parsed:
                self._check_board_known(sample.board_id)
                self._check_zone_known(sample.board_id, sample.zone_id)
                if sample.sample_id in known_ids:
                    raise CalibrationReleaseGateError(
                        f"duplicate sample_id {sample.sample_id!r} rejected to keep cohorts deterministic"
                    )
                existing.append(sample)
                known_ids.add(sample.sample_id)
                added.append(sample.sample_id)
            self._assert_cohort_workshop_disjoint(existing)
            self._state = replace(self._state, samples=tuple(existing))
            self._persist(self._state)
            return {
                "ingested_count": len(added),
                "sample_ids": added,
                "total_sample_count": len(existing),
            }

    def withdraw_samples(self, sample_ids: Sequence[str]) -> dict[str, Any]:
        target_ids = {str(item) for item in sample_ids}
        with self._lock:
            withdrawn: list[str] = []
            updated: list[ClickSample] = []
            for sample in self._state.samples:
                if sample.sample_id in target_ids and not sample.withdrawn:
                    updated.append(replace(sample, withdrawn=True))
                    withdrawn.append(sample.sample_id)
                else:
                    updated.append(sample)
            missing = target_ids - {item.sample_id for item in self._state.samples}
            if missing:
                raise CalibrationReleaseGateError(
                    f"cannot withdraw unknown sample_ids: {sorted(missing)}"
                )
            self._state = replace(self._state, samples=tuple(updated))
            self._persist(self._state)
            return {
                "withdrawn_count": len(withdrawn),
                "withdrawn_sample_ids": sorted(withdrawn),
                "active_sample_count": sum(1 for item in updated if not item.withdrawn),
            }

    def _assert_cohort_workshop_disjoint(self, samples: Sequence[ClickSample]) -> None:
        fit_workshops = {s.workshop_id for s in samples if s.cohort == "fit"}
        acceptance_workshops = {s.workshop_id for s in samples if s.cohort == "acceptance"}
        overlap = fit_workshops & acceptance_workshops
        if overlap:
            raise CalibrationReleaseGateError(
                "fit/acceptance sample leakage: workshop_ids present in both cohorts: "
                f"{sorted(overlap)}"
            )

    def _active_samples(
        self,
        board_id: str | None = None,
        cohort: str | None = None,
    ) -> list[ClickSample]:
        items = self._state.samples
        if board_id is not None:
            items = [s for s in items if s.board_id == board_id]
        if cohort is not None:
            items = [s for s in items if s.cohort == cohort]
        return [s for s in items if not s.withdrawn]

    # -------------------------------------------------------------- candidate
    def fit_candidate(
        self,
        candidate_version: str,
        board_ids: Sequence[str],
    ) -> CalibrationCandidate:
        board_tuple = tuple(str(item) for item in board_ids)
        for board_id in board_tuple:
            self._check_board_known(board_id)
        with self._lock:
            if any(item.candidate_version == candidate_version for item in self._state.candidates):
                raise CalibrationReleaseGateError(
                    f"candidate version {candidate_version!r} already fitted"
                )
            fit_samples = [
                sample
                for sample in self._active_samples(cohort="fit")
                if sample.board_id in board_tuple
            ]
            if not fit_samples:
                raise CalibrationReleaseGateError(
                    "cannot fit candidate without any active fit-cohort samples"
                )
            fit_workshops = tuple(sorted({sample.workshop_id for sample in fit_samples}))
            acceptance_overlap = set(fit_workshops) & {
                sample.workshop_id
                for sample in self._active_samples(cohort="acceptance")
                if sample.board_id in board_tuple
            }
            if acceptance_overlap:
                raise CalibrationReleaseGateError(
                    "fit/acceptance sample leakage detected before fitting: "
                    f"{sorted(acceptance_overlap)}"
                )
            temperature = fit_temperature_scaling(
                logits=[sample.logit for sample in fit_samples],
                binary_labels=[sample.label for sample in fit_samples],
            )
            candidate = CalibrationCandidate(
                candidate_version=candidate_version,
                baseline_version=self._state.active_version,
                fitted_temperature=temperature,
                fit_workshop_ids=fit_workshops,
                fit_sample_count=len(fit_samples),
                fit_sample_digest=gate_digest(fit_samples),
                board_ids=board_tuple,
            )
            self._state = replace(
                self._state,
                candidates=self._state.candidates + (candidate,),
            )
            self._persist(self._state)
            return candidate

    def _get_candidate(self, candidate_version: str) -> CalibrationCandidate:
        for candidate in self._state.candidates:
            if candidate.candidate_version == candidate_version:
                return candidate
        raise CalibrationReleaseGateError(f"unknown candidate version {candidate_version!r}")

    # ------------------------------------------------------------- acceptance
    def evaluate_acceptance(
        self,
        candidate_version: str,
        board_id: str,
    ) -> AcceptanceVerdict:
        self._check_board_known(board_id)
        with self._lock:
            candidate = self._get_candidate(candidate_version)
            if board_id not in candidate.board_ids:
                raise CalibrationReleaseGateError(
                    f"candidate {candidate_version!r} was not fitted for board {board_id!r}"
                )
            # TRAP-60：拟合工坊与验收工坊必须完全不相交。
            fit_workshops = set(candidate.fit_workshop_ids)
            acceptance_samples = [
                sample
                for sample in self._active_samples(board_id=board_id, cohort="acceptance")
            ]
            acceptance_workshops = tuple(
                sorted({sample.workshop_id for sample in acceptance_samples})
            )
            leakage = fit_workshops & set(acceptance_workshops)
            if leakage:
                raise CalibrationReleaseGateError(
                    "fit/acceptance sample leakage: acceptance workshops overlap fit workshops: "
                    f"{sorted(leakage)}"
                )
            withdrawn_for_board = tuple(
                sorted(
                    sample.sample_id
                    for sample in self._state.samples
                    if sample.board_id == board_id
                    and sample.cohort == "acceptance"
                    and sample.withdrawn
                )
            )
            sample_digest = gate_digest(acceptance_samples)
            zones = self._board_registry[board_id]
            zone_stats: list[ZoneAcceptanceStats] = []
            reason_codes: list[str] = []
            rejected_zones: list[str] = []
            for zone_id in zones:
                zone_samples = [sample for sample in acceptance_samples if sample.zone_id == zone_id]
                logits = [sample.logit for sample in zone_samples]
                labels = [sample.label for sample in zone_samples]
                uncalibrated = [self._sigmoid(logit) for logit in logits]
                calibrated = [
                    self._sigmoid(logit / max(candidate.fitted_temperature, 1e-3))
                    for logit in logits
                ]
                raw_ece = compute_expected_calibration_error(
                    uncalibrated, labels, num_bins=self._ece_num_bins
                )
                cal_ece = compute_expected_calibration_error(
                    calibrated, labels, num_bins=self._ece_num_bins
                )
                enough = len(zone_samples) >= self._min_zone_samples
                improvement = raw_ece - cal_ece
                improved = improvement >= self._min_ece_improvement
                if not enough:
                    reason_codes.append(f"ACCEPTANCE_INSUFFICIENT_SAMPLES:{zone_id}")
                    rejected_zones.append(zone_id)
                elif not improved:
                    reason_codes.append(f"ACCEPTANCE_ECE_NOT_IMPROVED:{zone_id}")
                    rejected_zones.append(zone_id)
                zone_stats.append(
                    ZoneAcceptanceStats(
                        zone_id=zone_id,
                        workshop_count=len({sample.workshop_id for sample in zone_samples}),
                        sample_count=len(zone_samples),
                        min_samples_required=self._min_zone_samples,
                        uncalibrated_ece=raw_ece,
                        calibrated_ece=cal_ece,
                        ece_improvement=improvement,
                        ece_improvement_required=self._min_ece_improvement,
                        has_enough_samples=enough,
                        ece_improved=improved,
                    )
                )
            if not acceptance_samples:
                reason_codes.insert(0, "ACCEPTANCE_NO_SAMPLES")
            passed = not rejected_zones and bool(acceptance_samples)
            verdict = AcceptanceVerdict(
                candidate_version=candidate_version,
                board_id=board_id,
                passed=passed,
                acceptance_workshop_ids=acceptance_workshops,
                acceptance_sample_count=len(acceptance_samples),
                acceptance_sample_digest=sample_digest,
                withdrawn_sample_ids=withdrawn_for_board,
                zone_stats=tuple(zone_stats),
                rejected_zone_ids=tuple(rejected_zones),
                reason_codes=tuple(reason_codes),
                status_code="ACCEPTANCE_PASSED" if passed else "ACCEPTANCE_HOLD",
            )
            # 同候选同榜重评：替换旧结论。
            kept_verdicts = tuple(
                item
                for item in self._state.verdicts
                if not (item.candidate_version == candidate_version and item.board_id == board_id)
            )
            self._state = replace(self._state, verdicts=kept_verdicts + (verdict,))
            self._persist(self._state)
            return verdict

    @staticmethod
    def _sigmoid(logit: float) -> float:
        if logit >= 0.0:
            exp_neg = math.exp(-min(logit, 60.0))
            return 1.0 / (1.0 + exp_neg)
        exp_pos = math.exp(max(logit, -60.0))
        return exp_pos / (1.0 + exp_pos)

    def _latest_verdict(
        self,
        candidate_version: str,
        board_id: str,
    ) -> AcceptanceVerdict | None:
        for verdict in reversed(self._state.verdicts):
            if verdict.candidate_version == candidate_version and verdict.board_id == board_id:
                return verdict
        return None

    def _is_verdict_fresh(self, verdict: AcceptanceVerdict) -> bool:
        """TRAP-61：验收结论绑定当时有效验收样本的规范化摘要。

        撤回（样本被标记 withdrawn 后移出有效集合）、新增或补录任何验收样本，
        都会使当前摘要偏离结论摘要，结论立即失效，不得据此放行新版。
        """
        current_samples = self._active_samples(
            board_id=verdict.board_id,
            cohort="acceptance",
        )
        return gate_digest(current_samples) == verdict.acceptance_sample_digest

    # -------------------------------------------------------------- coverage
    def resolve_coverage(self, candidate_version: str, board_id: str) -> VersionCoverageDecision:
        self._check_board_known(board_id)
        with self._lock:
            candidate = self._get_candidate(candidate_version)
            baseline_version = candidate.baseline_version
            verdict = self._latest_verdict(candidate_version, board_id)
            insufficient: list[str] = []
            rejected: list[str] = []
            reasons: list[str] = []
            candidate_active = (
                self._state.active_candidate_version == candidate_version
                and board_id in self._state.released_board_ids
            )
            fresh = bool(verdict) and self._is_verdict_fresh(verdict)
            if verdict is None:
                reasons.append("NO_ACCEPTANCE_VERDICT")
            elif not fresh:
                reasons.append("ACCEPTANCE_VERDICT_STALE")
            else:
                for stats in verdict.zone_stats:
                    if not stats.has_enough_samples:
                        insufficient.append(stats.zone_id)
                    elif not stats.ece_improved:
                        rejected.append(stats.zone_id)
                if insufficient:
                    reasons.append("ACCEPTANCE_INSUFFICIENT_SAMPLES")
                if rejected:
                    reasons.append("ACCEPTANCE_ECE_NOT_IMPROVED")
            all_accepted = fresh and bool(verdict) and verdict.passed and not insufficient and not rejected
            if all_accepted and candidate_active:
                effective_version = candidate_version
                reasons = ["RELEASED"]
            else:
                effective_version = baseline_version
                if not candidate_active:
                    reasons.append("CANDIDATE_NOT_RELEASED")
            return VersionCoverageDecision(
                board_id=board_id,
                effective_version=effective_version,
                candidate_version=candidate_version,
                baseline_version=baseline_version,
                candidate_active=candidate_active,
                all_zones_accepted=all_accepted,
                insufficient_sample_zone_ids=tuple(insufficient),
                rejected_zone_ids=tuple(rejected),
                reason_codes=tuple(reasons),
            )

    # --------------------------------------------------------------- release
    def publish_candidate(
        self,
        candidate_version: str,
        board_ids: Sequence[str] | None = None,
    ) -> ReleaseDecision:
        with self._lock:
            candidate = self._get_candidate(candidate_version)
            target_boards = (
                tuple(str(item) for item in board_ids)
                if board_ids is not None
                else candidate.board_ids
            )
            for board_id in target_boards:
                self._check_board_known(board_id)
                if board_id not in candidate.board_ids:
                    raise CalibrationReleaseGateError(
                        f"candidate {candidate_version!r} has no fit coverage for board {board_id!r}"
                    )
            decisions: list[VersionCoverageDecision] = []
            released: list[str] = []
            held_back: list[str] = []
            for board_id in target_boards:
                verdict = self._latest_verdict(candidate_version, board_id)
                fresh = bool(verdict) and self._is_verdict_fresh(verdict)
                if verdict is None:
                    held_back.append(board_id)
                    decisions.append(
                        self._hold_decision(candidate, board_id, ("NO_ACCEPTANCE_VERDICT",))
                    )
                    continue
                if not fresh:
                    # TRAP-61：样本撤回与发布并发，失效结论不得放行新版（含已发布榜的复验）。
                    held_back.append(board_id)
                    decisions.append(
                        self._hold_decision(candidate, board_id, ("ACCEPTANCE_VERDICT_STALE",))
                    )
                    continue
                if not verdict.passed:
                    held_back.append(board_id)
                    decisions.append(
                        self._hold_decision(
                            candidate,
                            board_id,
                            verdict.reason_codes or ("ACCEPTANCE_HOLD",),
                        )
                    )
                    continue
                released.append(board_id)
                decisions.append(
                    VersionCoverageDecision(
                        board_id=board_id,
                        effective_version=candidate_version,
                        candidate_version=candidate_version,
                        baseline_version=candidate.baseline_version,
                        candidate_active=True,
                        all_zones_accepted=True,
                        insufficient_sample_zone_ids=tuple(),
                        rejected_zone_ids=tuple(),
                        reason_codes=("RELEASED",),
                    )
                )
            retained = tuple(
                board_id
                for board_id in self._state.released_board_ids
                if board_id not in target_boards
            )
            new_released = tuple(sorted(set(retained) | set(released)))
            active_candidate = candidate_version if released else self._state.active_candidate_version
            self._state = replace(
                self._state,
                active_candidate_version=active_candidate,
                released_board_ids=new_released,
            )
            self._persist(self._state)
            return ReleaseDecision(
                candidate_version=candidate_version,
                released_board_ids=tuple(released),
                held_back_board_ids=tuple(held_back),
                board_decisions=tuple(decisions),
                status_code="RELEASED" if released and not held_back
                else "PARTIALLY_RELEASED" if released
                else "RELEASE_BLOCKED",
            )

    def _hold_decision(
        self,
        candidate: CalibrationCandidate,
        board_id: str,
        reason_codes: Sequence[str],
    ) -> VersionCoverageDecision:
        verdict = self._latest_verdict(candidate.candidate_version, board_id)
        insufficient = tuple(
            stats.zone_id for stats in (verdict.zone_stats if verdict else ()) if not stats.has_enough_samples
        )
        rejected = tuple(
            stats.zone_id
            for stats in (verdict.zone_stats if verdict else ())
            if stats.has_enough_samples and not stats.ece_improved
        )
        return VersionCoverageDecision(
            board_id=board_id,
            effective_version=candidate.baseline_version,
            candidate_version=candidate.candidate_version,
            baseline_version=candidate.baseline_version,
            candidate_active=False,
            all_zones_accepted=False,
            insufficient_sample_zone_ids=insufficient,
            rejected_zone_ids=rejected,
            reason_codes=tuple(reason_codes),
        )

    # ------------------------------------------------------------- pin / scorer
    def pin_board_version(
        self,
        board_id: str,
        pin_key: str | None = None,
    ) -> BoardVersionPin:
        """出榜时刻钉版：同一 ``pin_key`` 复取得到同一快照，保证整榜版本一致。

        一次出榜（如同一 ``run_id``）内所有片区请求都应携带相同 ``pin_key``，
        从而名次、展位与审计记录绑定同一版校准（TRAP-62）。
        """
        self._check_board_known(board_id)
        effective_key = pin_key or board_id
        with self._lock:
            for pin in self._state.pins:
                if pin.board_id == board_id and pin.pin_key == effective_key:
                    return pin
            candidate_version = (
                self._state.active_candidate_version
                if self._state.active_candidate_version
                and board_id in self._state.released_board_ids
                else self._state.active_version
            )
            if candidate_version == self._state.active_version or self._state.active_candidate_version is None:
                effective_version = self._state.active_version
                temperature = self._baseline_params.temperature
                reasons = ("BASELINE_ACTIVE",)
            else:
                coverage = self.resolve_coverage(self._state.active_candidate_version, board_id)
                effective_version = coverage.effective_version
                if coverage.new_version_active:
                    temperature = self._get_candidate(effective_version).fitted_temperature
                    reasons = ("NEW_VERSION_RELEASED",)
                else:
                    temperature = self._baseline_params.temperature
                    reasons = coverage.reason_codes or ("BASELINE_FALLBACK",)
            pin = BoardVersionPin(
                board_id=board_id,
                pin_key=effective_key,
                effective_version=effective_version,
                candidate_version=self._state.active_candidate_version or effective_version,
                baseline_version=self._state.active_version,
                fitted_temperature=temperature,
                pinned_at=_now_iso(),
                pin_digest=self._pin_digest(board_id, effective_key, effective_version, temperature),
                reason_codes=reasons,
            )
            self._state = replace(self._state, pins=self._state.pins + (pin,))
            self._persist(self._state)
            return pin

    @staticmethod
    def _pin_digest(board_id: str, pin_key: str, effective_version: str, temperature: float) -> str:
        canonical = json.dumps(
            {
                "board_id": board_id,
                "pin_key": pin_key,
                "effective_version": effective_version,
                "temperature": round(float(temperature), 6),
            },
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def build_scorer_for_pin(self, pin: BoardVersionPin) -> ArtisanDebiasScorerService:
        """按钉版快照构造打分服务：温度与版本号来自同一份钉版记录。"""
        with self._lock:
            if pin.effective_version == self._baseline_params.propensity_param_version:
                params = self._baseline_params
            else:
                candidate = self._get_candidate(pin.effective_version)
                params = replace(
                    self._baseline_params,
                    propensity_param_version=candidate.candidate_version,
                    temperature=candidate.fitted_temperature,
                )
            return ArtisanDebiasScorerService(params)

    def build_scorer(self, board_id: str, pin_key: str | None = None) -> tuple[ArtisanDebiasScorerService, BoardVersionPin]:
        pin = self.pin_board_version(board_id=board_id, pin_key=pin_key)
        return self.build_scorer_for_pin(pin), pin

    def effective_version(self, board_id: str) -> str:
        pin = self.pin_board_version(board_id)
        return pin.effective_version
