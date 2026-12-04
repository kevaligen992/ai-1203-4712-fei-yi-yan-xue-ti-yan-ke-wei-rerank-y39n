from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any
import uuid

from craft_workshop_rerank.calibration_release_gate import atomic_write_json
from craft_workshop_rerank.calibration_release_gate.contracts import BoardVersionPin
from craft_workshop_rerank.craft_mmr_reranker.contracts import MmrRerankResult
from craft_workshop_rerank.exposure_budget_book.contracts import ExposureBudgetBookReport

from .contracts import AuditRecordSummary, AuditReplayVerification, RankAuditEntry

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS workshop_rank_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    district_zone TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    policy_hash TEXT NOT NULL,
    coldstart_rule_version TEXT NOT NULL,
    propensity_param_version TEXT NOT NULL,
    input_digest TEXT NOT NULL,
    output_digest TEXT NOT NULL,
    valid_slot_count INTEGER NOT NULL,
    quarantined_count INTEGER NOT NULL,
    overlap_conflict_count INTEGER NOT NULL,
    ood_rejected_count INTEGER NOT NULL,
    ranked_count INTEGER NOT NULL,
    total_exposure_budget INTEGER NOT NULL,
    conservation_verified INTEGER NOT NULL,
    snapshot_path TEXT NOT NULL,
    result_json TEXT NOT NULL,
    board_id TEXT NOT NULL DEFAULT '',
    calibration_pin_digest TEXT NOT NULL DEFAULT '',
    calibration_candidate_version TEXT NOT NULL DEFAULT '',
    calibration_baseline_version TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_runs_versions
    ON workshop_rank_runs (coldstart_rule_version, propensity_param_version, created_at);
"""

# 钉版列索引单独创建，确保旧库先 ALTER 补列再建索引。
PIN_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_runs_board_pin
    ON workshop_rank_runs (board_id, calibration_pin_digest);
"""

# 旧版数据库（无钉版列）自动补列，保证历史台账可读。
_MIGRATION_COLUMNS = (
    ("board_id", "TEXT NOT NULL DEFAULT ''"),
    ("calibration_pin_digest", "TEXT NOT NULL DEFAULT ''"),
    ("calibration_candidate_version", "TEXT NOT NULL DEFAULT ''"),
    ("calibration_baseline_version", "TEXT NOT NULL DEFAULT ''"),
)


def compute_canonical_digest(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class WorkshopRankAuditService:
    def __init__(self, db_path: str | Path, snapshot_dir: str | Path) -> None:
        self._db_path = Path(db_path)
        self._snapshot_dir = Path(snapshot_dir)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._journal_mode = self._initialize_database()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def snapshot_dir(self) -> Path:
        return self._snapshot_dir

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _initialize_database(self) -> str:
        with self._connect() as conn:
            mode_row = conn.execute("PRAGMA journal_mode=WAL;").fetchone()
            conn.executescript(SCHEMA_SQL)
            existing_columns = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(workshop_rank_runs);").fetchall()
            }
            for column_name, column_ddl in _MIGRATION_COLUMNS:
                if column_name not in existing_columns:
                    conn.execute(
                        f"ALTER TABLE workshop_rank_runs ADD COLUMN {column_name} {column_ddl}"
                    )
            conn.executescript(PIN_INDEX_SQL)
            conn.commit()
            return str(mode_row[0]).lower() if mode_row else "wal"

    def record_rerank_run(
        self,
        district_zone: str,
        policy_version: str,
        policy_hash: str,
        coldstart_rule_version: str,
        propensity_param_version: str,
        input_payload: dict[str, Any],
        valid_slot_count: int,
        quarantined_count: int,
        overlap_conflict_count: int,
        rerank_result: MmrRerankResult,
        budget_report: ExposureBudgetBookReport,
        run_id: str | None = None,
        calibration_pin: BoardVersionPin | None = None,
    ) -> RankAuditEntry:
        effective_run_id = run_id or f"RUN-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:8]}"
        created_at = datetime.now(timezone.utc).isoformat()
        input_digest = compute_canonical_digest(input_payload)
        board_id = calibration_pin.board_id if calibration_pin is not None else ""
        pin_digest = calibration_pin.pin_digest if calibration_pin is not None else ""
        candidate_version = calibration_pin.candidate_version if calibration_pin is not None else ""
        baseline_version = calibration_pin.baseline_version if calibration_pin is not None else ""
        canonical_output = {
            "policy_version": policy_version,
            "policy_hash": policy_hash,
            "coldstart_rule_version": coldstart_rule_version,
            "propensity_param_version": propensity_param_version,
            "board_id": board_id,
            "calibration_pin": calibration_pin.to_dict() if calibration_pin is not None else None,
            "rerank_result": rerank_result.to_dict(),
            "budget_report": budget_report.to_dict(),
        }
        output_digest = compute_canonical_digest(canonical_output)
        snapshot_file = self._snapshot_dir / f"{effective_run_id}.json"
        snapshot_document = {
            "run_id": effective_run_id,
            "created_at": created_at,
            "district_zone": district_zone,
            "input_digest": input_digest,
            "output_digest": output_digest,
            "canonical_output": canonical_output,
        }
        atomic_write_json(snapshot_file, snapshot_document)
        result_json = json.dumps(canonical_output, ensure_ascii=False, sort_keys=True)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO workshop_rank_runs (
                    run_id, created_at, district_zone, policy_version, policy_hash,
                    coldstart_rule_version, propensity_param_version,
                    input_digest, output_digest, valid_slot_count,
                    quarantined_count, overlap_conflict_count, ood_rejected_count,
                    ranked_count, total_exposure_budget, conservation_verified,
                    snapshot_path, result_json,
                    board_id, calibration_pin_digest,
                    calibration_candidate_version, calibration_baseline_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    effective_run_id,
                    created_at,
                    district_zone,
                    policy_version,
                    policy_hash,
                    coldstart_rule_version,
                    propensity_param_version,
                    input_digest,
                    output_digest,
                    valid_slot_count,
                    quarantined_count,
                    overlap_conflict_count,
                    len(rerank_result.excluded_ood_ids),
                    len(rerank_result.ranked_items),
                    budget_report.total_budget,
                    1 if budget_report.conservation_verified else 0,
                    str(snapshot_file),
                    result_json,
                    board_id,
                    pin_digest,
                    candidate_version,
                    baseline_version,
                ),
            )
            conn.commit()
        return RankAuditEntry(
            run_id=effective_run_id,
            created_at=created_at,
            district_zone=district_zone,
            policy_version=policy_version,
            policy_hash=policy_hash,
            coldstart_rule_version=coldstart_rule_version,
            propensity_param_version=propensity_param_version,
            input_digest=input_digest,
            output_digest=output_digest,
            valid_slot_count=valid_slot_count,
            quarantined_count=quarantined_count,
            overlap_conflict_count=overlap_conflict_count,
            ood_rejected_count=len(rerank_result.excluded_ood_ids),
            ranked_count=len(rerank_result.ranked_items),
            total_exposure_budget=budget_report.total_budget,
            conservation_verified=budget_report.conservation_verified,
            snapshot_path=str(snapshot_file),
            payload_snapshot=snapshot_document,
            board_id=board_id,
            calibration_pin_digest=pin_digest,
            calibration_candidate_version=candidate_version,
            calibration_baseline_version=baseline_version,
        )

    def list_runs(
        self,
        limit: int = 20,
        coldstart_rule_version: str | None = None,
        propensity_param_version: str | None = None,
    ) -> list[AuditRecordSummary]:
        clauses: list[str] = []
        params: list[Any] = []
        if coldstart_rule_version:
            clauses.append("coldstart_rule_version = ?")
            params.append(coldstart_rule_version)
        if propensity_param_version:
            clauses.append("propensity_param_version = ?")
            params.append(propensity_param_version)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        query = (
            "SELECT run_id, created_at, district_zone, policy_version, "
            "coldstart_rule_version, propensity_param_version, output_digest, "
            "ranked_count, conservation_verified, snapshot_path, "
            "board_id, calibration_pin_digest "
            f"FROM workshop_rank_runs {where_sql} ORDER BY created_at DESC LIMIT ?"
        )
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [
            AuditRecordSummary(
                run_id=str(row["run_id"]),
                created_at=str(row["created_at"]),
                district_zone=str(row["district_zone"]),
                policy_version=str(row["policy_version"]),
                coldstart_rule_version=str(row["coldstart_rule_version"]),
                propensity_param_version=str(row["propensity_param_version"]),
                output_digest=str(row["output_digest"]),
                ranked_count=int(row["ranked_count"]),
                conservation_verified=bool(row["conservation_verified"]),
                snapshot_path=str(row["snapshot_path"]),
                board_id=str(row["board_id"]),
                calibration_pin_digest=str(row["calibration_pin_digest"]),
            )
            for row in rows
        ]

    def get_run_record(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM workshop_rank_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        record = dict(row)
        record["conservation_verified"] = bool(record["conservation_verified"])
        record["result_payload"] = json.loads(record.pop("result_json"))
        return record

    def verify_replay(self, run_id: str) -> AuditReplayVerification:
        record = self.get_run_record(run_id)
        if record is None:
            return AuditReplayVerification(
                run_id=run_id,
                snapshot_exists=False,
                digest_matched=False,
                expected_digest="",
                actual_digest="",
                coldstart_rule_version="",
                propensity_param_version="",
                status_code="RUN_NOT_FOUND",
            )
        snapshot_path = Path(str(record["snapshot_path"]))
        expected_digest = str(record["output_digest"])
        if not snapshot_path.is_file():
            return AuditReplayVerification(
                run_id=run_id,
                snapshot_exists=False,
                digest_matched=False,
                expected_digest=expected_digest,
                actual_digest="",
                coldstart_rule_version=str(record["coldstart_rule_version"]),
                propensity_param_version=str(record["propensity_param_version"]),
                status_code="SNAPSHOT_MISSING",
            )
        snapshot_data = json.loads(snapshot_path.read_text(encoding="utf-8"))
        actual_digest = compute_canonical_digest(snapshot_data.get("canonical_output", {}))
        matched = actual_digest == expected_digest
        return AuditReplayVerification(
            run_id=run_id,
            snapshot_exists=True,
            digest_matched=matched,
            expected_digest=expected_digest,
            actual_digest=actual_digest,
            coldstart_rule_version=str(record["coldstart_rule_version"]),
            propensity_param_version=str(record["propensity_param_version"]),
            status_code="REPLAY_VERIFIED" if matched else "DIGEST_MISMATCH",
        )
