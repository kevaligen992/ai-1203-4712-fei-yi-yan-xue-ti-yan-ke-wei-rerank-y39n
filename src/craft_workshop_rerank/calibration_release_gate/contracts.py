from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Sequence


@dataclass(frozen=True)
class ClickSample:
    """单条工坊点击校准样本。

    ``cohort`` 只能取 ``fit``（拟合工坊）或 ``acceptance``（验收工坊），
    两群在工坊维度物理隔离，禁止同一工坊的样本同时进入两群。
    """

    sample_id: str
    workshop_id: str
    board_id: str
    zone_id: str
    cohort: str
    logit: float
    label: int
    withdrawn: bool = False

    def __post_init__(self) -> None:
        if self.cohort not in ("fit", "acceptance"):
            raise ValueError(f"cohort must be 'fit' or 'acceptance', got: {self.cohort!r}")
        object.__setattr__(self, "label", 1 if int(self.label) > 0 else 0)

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ClickSample":
        return cls(
            sample_id=str(payload["sample_id"]),
            workshop_id=str(payload["workshop_id"]),
            board_id=str(payload["board_id"]),
            zone_id=str(payload["zone_id"]),
            cohort=str(payload["cohort"]),
            logit=float(payload["logit"]),
            label=int(payload.get("label", 0)),
            withdrawn=bool(payload.get("withdrawn", False)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "workshop_id": self.workshop_id,
            "board_id": self.board_id,
            "zone_id": self.zone_id,
            "cohort": self.cohort,
            "logit": self.logit,
            "label": self.label,
            "withdrawn": self.withdrawn,
        }


@dataclass(frozen=True)
class CalibrationCandidate:
    """新版校准候选：温度在拟合工坊样本上拟合得到。"""

    candidate_version: str
    baseline_version: str
    fitted_temperature: float
    fit_workshop_ids: tuple[str, ...]
    fit_sample_count: int
    fit_sample_digest: str
    board_ids: tuple[str, ...]
    status: str = "FITTED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_version": self.candidate_version,
            "baseline_version": self.baseline_version,
            "fitted_temperature": round(self.fitted_temperature, 6),
            "fit_workshop_ids": list(self.fit_workshop_ids),
            "fit_sample_count": self.fit_sample_count,
            "fit_sample_digest": self.fit_sample_digest,
            "board_ids": list(self.board_ids),
            "status": self.status,
        }


@dataclass(frozen=True)
class ZoneAcceptanceStats:
    zone_id: str
    workshop_count: int
    sample_count: int
    min_samples_required: int
    uncalibrated_ece: float
    calibrated_ece: float
    ece_improvement: float
    ece_improvement_required: float
    has_enough_samples: bool
    ece_improved: bool

    @property
    def zone_passed(self) -> bool:
        return self.has_enough_samples and self.ece_improved

    def to_dict(self) -> dict[str, Any]:
        return {
            "zone_id": self.zone_id,
            "workshop_count": self.workshop_count,
            "sample_count": self.sample_count,
            "min_samples_required": self.min_samples_required,
            "uncalibrated_ece": round(self.uncalibrated_ece, 6),
            "calibrated_ece": round(self.calibrated_ece, 6),
            "ece_improvement": round(self.ece_improvement, 6),
            "ece_improvement_required": self.ece_improvement_required,
            "has_enough_samples": self.has_enough_samples,
            "ece_improved": self.ece_improved,
            "zone_passed": self.zone_passed,
        }


@dataclass(frozen=True)
class AcceptanceVerdict:
    """验收结论：绑定验收样本摘要，样本撤回后结论立即失效，不得放行新版。"""

    candidate_version: str
    board_id: str
    passed: bool
    acceptance_workshop_ids: tuple[str, ...]
    acceptance_sample_count: int
    acceptance_sample_digest: str
    withdrawn_sample_ids: tuple[str, ...]
    zone_stats: tuple[ZoneAcceptanceStats, ...]
    rejected_zone_ids: tuple[str, ...]
    reason_codes: tuple[str, ...]
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_version": self.candidate_version,
            "board_id": self.board_id,
            "passed": self.passed,
            "acceptance_workshop_ids": list(self.acceptance_workshop_ids),
            "acceptance_sample_count": self.acceptance_sample_count,
            "acceptance_sample_digest": self.acceptance_sample_digest,
            "withdrawn_sample_ids": list(self.withdrawn_sample_ids),
            "zone_stats": [item.to_dict() for item in self.zone_stats],
            "rejected_zone_ids": list(self.rejected_zone_ids),
            "reason_codes": list(self.reason_codes),
            "status_code": self.status_code,
        }


@dataclass(frozen=True)
class VersionCoverageDecision:
    """单张榜的版本覆盖裁决：整张榜要么整榜新版、要么整榜旧版。"""

    board_id: str
    effective_version: str
    candidate_version: str
    baseline_version: str
    candidate_active: bool
    all_zones_accepted: bool
    insufficient_sample_zone_ids: tuple[str, ...]
    rejected_zone_ids: tuple[str, ...]
    reason_codes: tuple[str, ...]

    @property
    def new_version_active(self) -> bool:
        return self.effective_version == self.candidate_version

    def to_dict(self) -> dict[str, Any]:
        return {
            "board_id": self.board_id,
            "effective_version": self.effective_version,
            "candidate_version": self.candidate_version,
            "baseline_version": self.baseline_version,
            "candidate_active": self.candidate_active,
            "new_version_active": self.new_version_active,
            "all_zones_accepted": self.all_zones_accepted,
            "insufficient_sample_zone_ids": list(self.insufficient_sample_zone_ids),
            "rejected_zone_ids": list(self.rejected_zone_ids),
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class ReleaseDecision:
    """发布回执：写明每张榜实际生效的校准版本。"""

    candidate_version: str
    released_board_ids: tuple[str, ...]
    held_back_board_ids: tuple[str, ...]
    board_decisions: tuple[VersionCoverageDecision, ...]
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_version": self.candidate_version,
            "status_code": self.status_code,
            "released_board_ids": list(self.released_board_ids),
            "held_back_board_ids": list(self.held_back_board_ids),
            "board_decisions": [item.to_dict() for item in self.board_decisions],
        }


@dataclass(frozen=True)
class BoardVersionPin:
    """出榜时刻的版本钉选快照：同一张榜的名次、展位与审计记录共用同一版校准。"""

    board_id: str
    pin_key: str
    effective_version: str
    candidate_version: str
    baseline_version: str
    fitted_temperature: float
    pinned_at: str
    pin_digest: str
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "board_id": self.board_id,
            "pin_key": self.pin_key,
            "effective_version": self.effective_version,
            "candidate_version": self.candidate_version,
            "baseline_version": self.baseline_version,
            "fitted_temperature": round(self.fitted_temperature, 6),
            "pinned_at": self.pinned_at,
            "pin_digest": self.pin_digest,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class ReleaseGateState:
    """发布闸的可序列化全量状态（原子 JSON 落盘，供进程重启与跨 CLI 复放）。"""

    active_version: str
    min_zone_samples: int
    min_ece_improvement: float
    samples: tuple[ClickSample, ...] = field(default_factory=tuple)
    candidates: tuple[CalibrationCandidate, ...] = field(default_factory=tuple)
    verdicts: tuple[AcceptanceVerdict, ...] = field(default_factory=tuple)
    active_candidate_version: str | None = None
    released_board_ids: tuple[str, ...] = field(default_factory=tuple)
    pins: tuple[BoardVersionPin, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "active_version": self.active_version,
            "min_zone_samples": self.min_zone_samples,
            "min_ece_improvement": self.min_ece_improvement,
            "active_candidate_version": self.active_candidate_version,
            "released_board_ids": list(self.released_board_ids),
            "samples": [item.to_dict() for item in self.samples],
            "candidates": [item.to_dict() for item in self.candidates],
            "verdicts": [item.to_dict() for item in self.verdicts],
            "pins": [item.to_dict() for item in self.pins],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ReleaseGateState":
        return cls(
            active_version=str(payload["active_version"]),
            min_zone_samples=int(payload.get("min_zone_samples", 8)),
            min_ece_improvement=float(payload.get("min_ece_improvement", 0.02)),
            active_candidate_version=(
                str(payload["active_candidate_version"])
                if payload.get("active_candidate_version")
                else None
            ),
            released_board_ids=tuple(str(item) for item in payload.get("released_board_ids", [])),
            samples=tuple(ClickSample.from_dict(item) for item in payload.get("samples", [])),
            candidates=tuple(
                CalibrationCandidate(
                    candidate_version=str(item["candidate_version"]),
                    baseline_version=str(item["baseline_version"]),
                    fitted_temperature=float(item["fitted_temperature"]),
                    fit_workshop_ids=tuple(str(v) for v in item["fit_workshop_ids"]),
                    fit_sample_count=int(item["fit_sample_count"]),
                    fit_sample_digest=str(item["fit_sample_digest"]),
                    board_ids=tuple(str(v) for v in item["board_ids"]),
                    status=str(item.get("status", "FITTED")),
                )
                for item in payload.get("candidates", [])
            ),
            verdicts=tuple(_verdict_from_dict(item) for item in payload.get("verdicts", [])),
            pins=tuple(
                BoardVersionPin(
                    board_id=str(item["board_id"]),
                    pin_key=str(item.get("pin_key", item["board_id"])),
                    effective_version=str(item["effective_version"]),
                    candidate_version=str(item["candidate_version"]),
                    baseline_version=str(item["baseline_version"]),
                    fitted_temperature=float(item["fitted_temperature"]),
                    pinned_at=str(item["pinned_at"]),
                    pin_digest=str(item["pin_digest"]),
                    reason_codes=tuple(str(v) for v in item.get("reason_codes", [])),
                )
                for item in payload.get("pins", [])
            ),
        )


def _verdict_from_dict(payload: dict[str, Any]) -> AcceptanceVerdict:
    return AcceptanceVerdict(
        candidate_version=str(payload["candidate_version"]),
        board_id=str(payload["board_id"]),
        passed=bool(payload["passed"]),
        acceptance_workshop_ids=tuple(str(v) for v in payload["acceptance_workshop_ids"]),
        acceptance_sample_count=int(payload["acceptance_sample_count"]),
        acceptance_sample_digest=str(payload["acceptance_sample_digest"]),
        withdrawn_sample_ids=tuple(str(v) for v in payload.get("withdrawn_sample_ids", [])),
        zone_stats=tuple(
            ZoneAcceptanceStats(
                zone_id=str(item["zone_id"]),
                workshop_count=int(item["workshop_count"]),
                sample_count=int(item["sample_count"]),
                min_samples_required=int(item["min_samples_required"]),
                uncalibrated_ece=float(item["uncalibrated_ece"]),
                calibrated_ece=float(item["calibrated_ece"]),
                ece_improvement=float(item["ece_improvement"]),
                ece_improvement_required=float(item["ece_improvement_required"]),
                has_enough_samples=bool(item["has_enough_samples"]),
                ece_improved=bool(item["ece_improved"]),
            )
            for item in payload.get("zone_stats", [])
        ),
        rejected_zone_ids=tuple(str(v) for v in payload.get("rejected_zone_ids", [])),
        reason_codes=tuple(str(v) for v in payload.get("reason_codes", [])),
        status_code=str(payload.get("status_code", "ACCEPTANCE_HOLD")),
    )


def gate_digest(samples: Sequence[ClickSample]) -> str:
    """对样本集合计算规范化 SHA-256 摘要，用于把验收结论钉死在当时的样本快照上。"""
    canonical = json.dumps(
        [item.to_dict() for item in samples],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
