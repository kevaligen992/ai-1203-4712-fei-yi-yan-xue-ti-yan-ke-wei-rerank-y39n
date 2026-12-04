from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RankAuditEntry:
    run_id: str
    created_at: str
    district_zone: str
    policy_version: str
    policy_hash: str
    coldstart_rule_version: str
    propensity_param_version: str
    input_digest: str
    output_digest: str
    valid_slot_count: int
    quarantined_count: int
    overlap_conflict_count: int
    ood_rejected_count: int
    ranked_count: int
    total_exposure_budget: int
    conservation_verified: bool
    snapshot_path: str
    payload_snapshot: dict[str, Any]
    board_id: str = ""
    calibration_pin_digest: str = ""
    calibration_candidate_version: str = ""
    calibration_baseline_version: str = ""

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "district_zone": self.district_zone,
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "coldstart_rule_version": self.coldstart_rule_version,
            "propensity_param_version": self.propensity_param_version,
            "board_id": self.board_id,
            "calibration_pin_digest": self.calibration_pin_digest,
            "calibration_candidate_version": self.calibration_candidate_version,
            "calibration_baseline_version": self.calibration_baseline_version,
            "input_digest": self.input_digest,
            "output_digest": self.output_digest,
            "valid_slot_count": self.valid_slot_count,
            "quarantined_count": self.quarantined_count,
            "overlap_conflict_count": self.overlap_conflict_count,
            "ood_rejected_count": self.ood_rejected_count,
            "ranked_count": self.ranked_count,
            "total_exposure_budget": self.total_exposure_budget,
            "conservation_verified": self.conservation_verified,
            "snapshot_path": self.snapshot_path,
        }


@dataclass(frozen=True)
class AuditRecordSummary:
    run_id: str
    created_at: str
    district_zone: str
    policy_version: str
    coldstart_rule_version: str
    propensity_param_version: str
    output_digest: str
    ranked_count: int
    conservation_verified: bool
    snapshot_path: str
    board_id: str = ""
    calibration_pin_digest: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at,
            "district_zone": self.district_zone,
            "policy_version": self.policy_version,
            "coldstart_rule_version": self.coldstart_rule_version,
            "propensity_param_version": self.propensity_param_version,
            "board_id": self.board_id,
            "calibration_pin_digest": self.calibration_pin_digest,
            "output_digest": self.output_digest,
            "ranked_count": self.ranked_count,
            "conservation_verified": self.conservation_verified,
            "snapshot_path": self.snapshot_path,
        }


@dataclass(frozen=True)
class AuditReplayVerification:
    run_id: str
    snapshot_exists: bool
    digest_matched: bool
    expected_digest: str
    actual_digest: str
    coldstart_rule_version: str
    propensity_param_version: str
    status_code: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "snapshot_exists": self.snapshot_exists,
            "digest_matched": self.digest_matched,
            "expected_digest": self.expected_digest,
            "actual_digest": self.actual_digest,
            "coldstart_rule_version": self.coldstart_rule_version,
            "propensity_param_version": self.propensity_param_version,
            "status_code": self.status_code,
        }
