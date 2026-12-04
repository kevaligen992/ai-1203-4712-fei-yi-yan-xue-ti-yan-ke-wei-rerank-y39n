from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .calibration_release_gate import (
    CalibrationReleaseGateError,
    CalibrationReleaseGateService,
    ClickSample,
)
from .coldstart_floor_ctl import ColdStartFloorControlService, ColdStartFloorRule
from .config_loader import build_calibration_gate, load_runtime_config
from .craft_mmr_reranker import MmrCandidateInput, MmrRerankBatchRequest
from .exposure_budget_book import BudgetConservationError
from .pipeline import CraftWorkshopRerankPipeline

ROUTE_CATALOG = (
    {"method": "GET", "path": "/healthz", "module": "system", "summary": "Liveness and WAL store status"},
    {"method": "GET", "path": "/routes", "module": "system", "summary": "List available API routes"},
    {"method": "POST", "path": "/api/slots/load", "module": "session_slot_loader", "summary": "Validate slots and detect version overlaps"},
    {"method": "POST", "path": "/api/scoring/debias", "module": "artisan_debias_scorer", "summary": "IPS debiasing, RRF/quantile fusion, and OOD check"},
    {"method": "POST", "path": "/api/coldstart/resolve", "module": "coldstart_floor_ctl", "summary": "Resolve cold-start floor rules by explicit priority"},
    {"method": "POST", "path": "/api/urgency/score", "module": "countdown_urgency", "summary": "Compute stable countdown urgency logits and softmax"},
    {"method": "POST", "path": "/api/rerank/mmr", "module": "craft_mmr_reranker", "summary": "Run single or batch MMR diversity reranking"},
    {"method": "POST", "path": "/api/budget/allocate", "module": "exposure_budget_book", "summary": "Allocate booth exposure via largest-remainder method"},
    {"method": "POST", "path": "/api/pipeline/rerank", "module": "pipeline", "summary": "Execute full end-to-end workshop reranking and persist audit"},
    {"method": "GET", "path": "/api/audit/runs", "module": "workshop_rank_audit", "summary": "List audited rerank runs from SQLite WAL"},
    {"method": "GET", "path": "/api/audit/replay", "module": "workshop_rank_audit", "summary": "Verify deterministic replay digest for a run_id"},
    {"method": "POST", "path": "/api/calibration/samples/ingest", "module": "calibration_release_gate", "summary": "Ingest fit/acceptance click samples with workshop-level cohort isolation"},
    {"method": "POST", "path": "/api/calibration/samples/withdraw", "module": "calibration_release_gate", "summary": "Withdraw click samples and invalidate bound acceptance verdicts"},
    {"method": "POST", "path": "/api/calibration/candidate/fit", "module": "calibration_release_gate", "summary": "Fit a new calibration temperature on fit-cohort workshops only"},
    {"method": "POST", "path": "/api/calibration/acceptance/evaluate", "module": "calibration_release_gate", "summary": "Evaluate per-zone acceptance on isolated acceptance workshops"},
    {"method": "POST", "path": "/api/calibration/publish", "module": "calibration_release_gate", "summary": "Publish candidate per board; stale verdicts cannot release the new version"},
    {"method": "GET", "path": "/api/calibration/coverage", "module": "calibration_release_gate", "summary": "Resolve the effective calibration version for a board with zone-level reasons"},
    {"method": "GET", "path": "/api/calibration/state", "module": "calibration_release_gate", "summary": "Inspect the full release gate state"},
)


class CraftWorkshopHttpServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        pipeline: CraftWorkshopRerankPipeline,
        calibration_gate: CalibrationReleaseGateService | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.calibration_gate = calibration_gate
        super().__init__(server_address, CraftWorkshopRequestHandler)


class CraftWorkshopRequestHandler(BaseHTTPRequestHandler):
    server: CraftWorkshopHttpServer

    def log_message(self, format_text: str, *args: Any) -> None:
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(int(status))
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        content_length = int(raw_len) if raw_len.isdigit() else 0
        if content_length <= 0:
            return {}
        raw_bytes = self.rfile.read(content_length)
        parsed = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("request body must be a JSON object")
        return parsed

    def do_GET(self) -> None:
        parsed_url = urlparse(self.path)
        route_path = parsed_url.path.rstrip("/") or "/"
        query_map = parse_qs(parsed_url.query)
        pipeline = self.server.pipeline
        if route_path == "/healthz":
            gate_state = None
            if self.server.calibration_gate is not None:
                state = self.server.calibration_gate.state
                gate_state = {
                    "gate_active": True,
                    "active_version": state.active_version,
                    "active_candidate_version": state.active_candidate_version,
                    "released_board_ids": list(state.released_board_ids),
                }
            else:
                gate_state = {"gate_active": False}
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "craft_workshop_rerank",
                    "journal_mode": pipeline.audit_service.journal_mode,
                    "config": pipeline.config.to_summary_dict(),
                    "calibration_gate": gate_state,
                },
            )
            return
        if route_path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)})
            return
        if route_path == "/api/audit/runs":
            limit_str = query_map.get("limit", ["20"])[0]
            limit_val = int(limit_str) if limit_str.isdigit() else 20
            cs_ver = query_map.get("coldstart_rule_version", [None])[0]
            prop_ver = query_map.get("propensity_param_version", [None])[0]
            runs = pipeline.audit_service.list_runs(
                limit=limit_val,
                coldstart_rule_version=cs_ver,
                propensity_param_version=prop_ver,
            )
            self._send_json(HTTPStatus.OK, {"runs": [entry.to_dict() for entry in runs]})
            return
        if route_path == "/api/audit/replay":
            run_id = query_map.get("run_id", [""])[0].strip()
            if not run_id:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "run_id query parameter is required"})
                return
            verification = pipeline.audit_service.verify_replay(run_id)
            code = HTTPStatus.OK if verification.status_code == "REPLAY_VERIFIED" else HTTPStatus.NOT_FOUND
            self._send_json(code, verification.to_dict())
            return
        if route_path == "/api/calibration/coverage":
            gate = self.server.calibration_gate
            if gate is None:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "calibration release gate is not configured"})
                return
            board_id = query_map.get("board_id", [""])[0].strip()
            candidate_version = query_map.get("candidate_version", [None])[0]
            if not board_id:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "board_id query parameter is required"})
                return
            target_candidate = candidate_version or (
                gate.state.active_candidate_version or gate.state.active_version
            )
            decision = gate.resolve_coverage(target_candidate, board_id)
            self._send_json(HTTPStatus.OK, decision.to_dict())
            return
        if route_path == "/api/calibration/state":
            gate = self.server.calibration_gate
            if gate is None:
                self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "calibration release gate is not configured"})
                return
            self._send_json(HTTPStatus.OK, gate.snapshot_state())
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"route not found: {route_path}"})

    def do_POST(self) -> None:
        parsed_url = urlparse(self.path)
        route_path = parsed_url.path.rstrip("/") or "/"
        pipeline = self.server.pipeline
        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid JSON payload: {exc}"})
            return
        try:
            if route_path == "/api/slots/load":
                report = pipeline.loader.load_slots(body)
                self._send_json(HTTPStatus.OK, report.to_dict())
                return
            if route_path == "/api/scoring/debias":
                load_report = pipeline.loader.load_slots(body)
                score_report = pipeline.debias_scorer.score_slots(load_report.valid_slots)
                self._send_json(HTTPStatus.OK, score_report.to_dict())
                return
            if route_path == "/api/coldstart/resolve":
                load_report = pipeline.loader.load_slots(body)
                raw_rules = body.get("rules")
                if isinstance(raw_rules, list):
                    rule_objs = [ColdStartFloorRule.from_dict(item) for item in raw_rules]
                    resolver = ColdStartFloorControlService(
                        rule_version=str(body.get("rule_version") or pipeline.config.coldstart_rule_version),
                        rules=rule_objs,
                        open_days_threshold=pipeline.config.coldstart_open_days_threshold,
                        impressions_threshold=pipeline.config.coldstart_impressions_threshold,
                    )
                else:
                    resolver = pipeline.coldstart_ctl
                cs_report = resolver.evaluate_pool(load_report.valid_slots)
                self._send_json(HTTPStatus.OK, cs_report.to_dict())
                return
            if route_path == "/api/urgency/score":
                if "raw_logits" in body and "slot_ids" in body:
                    urg_report = pipeline.urgency_service.score_custom_logits(
                        slot_ids=[str(item) for item in body["slot_ids"]],
                        raw_logits=[float(val) for val in body["raw_logits"]],
                    )
                else:
                    load_report = pipeline.loader.load_slots(body)
                    urg_report = pipeline.urgency_service.score_slots(load_report.valid_slots)
                self._send_json(HTTPStatus.OK, urg_report.to_dict())
                return
            if route_path == "/api/rerank/mmr":
                raw_requests = body.get("requests")
                if isinstance(raw_requests, list):
                    batch_reqs = [self._parse_mmr_request(item) for item in raw_requests]
                    batch_results = pipeline.mmr_reranker.rerank_batch(batch_reqs)
                    self._send_json(
                        HTTPStatus.OK,
                        {"results": [res.to_dict() for res in batch_results]},
                    )
                    return
                single_req = self._parse_mmr_request(body)
                single_res = pipeline.mmr_reranker.rerank_single(single_req)
                self._send_json(HTTPStatus.OK, single_res.to_dict())
                return
            if route_path == "/api/budget/allocate":
                total_budget = int(body.get("total_exposure_slots", pipeline.config.default_total_exposure_slots))
                weights = {str(key): float(val) for key, val in (body.get("category_weights") or {}).items()}
                floors = {str(key): int(val) for key, val in (body.get("category_min_floors") or {}).items()}
                plan_id = str(body.get("plan_id") or "api-exposure-plan")
                budget_report = pipeline.budget_book.allocate_category_plan(
                    category_weights=weights,
                    category_min_floors=floors,
                    total_budget=total_budget,
                    plan_id=plan_id,
                )
                self._send_json(HTTPStatus.OK, budget_report.to_dict())
                return
            if route_path == "/api/pipeline/rerank":
                custom_rules = None
                if isinstance(body.get("rules"), list):
                    custom_rules = [ColdStartFloorRule.from_dict(item) for item in body["rules"]]
                output = pipeline.execute(
                    slot_payload=body,
                    custom_rules=custom_rules,
                    custom_rule_version=body.get("rule_version"),
                    top_k=int(body["top_k"]) if "top_k" in body else None,
                    total_exposure_budget=(
                        int(body["total_exposure_slots"]) if "total_exposure_slots" in body else None
                    ),
                    run_id=body.get("run_id"),
                    board_id=body.get("board_id"),
                )
                self._send_json(HTTPStatus.OK, output.to_dict())
                return
            if route_path.startswith("/api/calibration/"):
                self._handle_calibration_route(route_path, body)
                return
        except (ValueError, KeyError, BudgetConservationError, CalibrationReleaseGateError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"route not found: {route_path}"})

    def _handle_calibration_route(self, route_path: str, body: dict[str, Any]) -> None:
        gate = self.server.calibration_gate
        if gate is None:
            self._send_json(
                HTTPStatus.SERVICE_UNAVAILABLE,
                {"error": "calibration release gate is not configured"},
            )
            return
        if route_path == "/api/calibration/samples/ingest":
            raw_samples = body.get("samples")
            if not isinstance(raw_samples, list):
                raise CalibrationReleaseGateError("samples must be a list")
            report = gate.ingest_samples([ClickSample.from_dict(item) for item in raw_samples])
            self._send_json(HTTPStatus.OK, report)
            return
        if route_path == "/api/calibration/samples/withdraw":
            raw_ids = body.get("sample_ids")
            if not isinstance(raw_ids, list):
                raise CalibrationReleaseGateError("sample_ids must be a list")
            report = gate.withdraw_samples([str(item) for item in raw_ids])
            self._send_json(HTTPStatus.OK, report)
            return
        if route_path == "/api/calibration/candidate/fit":
            candidate = gate.fit_candidate(
                candidate_version=str(body["candidate_version"]),
                board_ids=[str(item) for item in body.get("board_ids", [])],
            )
            self._send_json(HTTPStatus.OK, candidate.to_dict())
            return
        if route_path == "/api/calibration/acceptance/evaluate":
            verdict = gate.evaluate_acceptance(
                candidate_version=str(body["candidate_version"]),
                board_id=str(body["board_id"]),
            )
            self._send_json(HTTPStatus.OK, verdict.to_dict())
            return
        if route_path == "/api/calibration/publish":
            board_ids = body.get("board_ids")
            decision = gate.publish_candidate(
                candidate_version=str(body["candidate_version"]),
                board_ids=[str(item) for item in board_ids] if isinstance(board_ids, list) else None,
            )
            status = HTTPStatus.OK if decision.status_code != "RELEASE_BLOCKED" else HTTPStatus.CONFLICT
            self._send_json(status, decision.to_dict())
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"route not found: {route_path}"})

    def _parse_mmr_request(self, payload: dict[str, Any]) -> MmrRerankBatchRequest:
        raw_candidates = payload.get("candidates")
        if not isinstance(raw_candidates, list):
            raise ValueError("candidates must be a list")
        parsed_candidates: list[MmrCandidateInput] = []
        for item in raw_candidates:
            parsed_candidates.append(
                MmrCandidateInput(
                    slot_id=str(item["slot_id"]),
                    workshop_id=str(item["workshop_id"]),
                    workshop_name=str(item.get("workshop_name", item["workshop_id"])),
                    craft_category=str(item["craft_category"]),
                    base_rank_score=float(item["base_rank_score"]),
                    calibrated_prob=float(item.get("calibrated_prob", 0.5)),
                    urgency_score=float(item.get("urgency_score", 0.5)),
                    coldstart_boost=float(item.get("coldstart_boost", 0.0)),
                    guaranteed_top_rank=int(item["guaranteed_top_rank"]) if item.get("guaranteed_top_rank") else None,
                    is_coldstart=bool(item.get("is_coldstart", False)),
                    is_ood_rejected=bool(item.get("is_ood_rejected", False)),
                    feature_vector=tuple(float(val) for val in item.get("feature_vector", [0.5, 0.5, 0.5, 0.5])),
                    relevance_grade=int(item.get("relevance_grade", 0)),
                )
            )
        return MmrRerankBatchRequest(
            request_id=str(payload.get("request_id") or "api-mmr-req"),
            candidates=tuple(parsed_candidates),
            top_k=int(payload["top_k"]) if payload.get("top_k") is not None else None,
        )


def build_http_server(
    host: str,
    port: int,
    config_dir: str | Path = "configs",
    data_dir: str | Path = "data",
    rules_file: str | Path | None = None,
) -> CraftWorkshopHttpServer:
    runtime_config = load_runtime_config(config_dir=config_dir, rules_file=rules_file)
    data_root = Path(data_dir)
    calibration_gate = (
        build_calibration_gate(
            config=runtime_config,
            state_path=data_root / "calibration_release_gate.json",
        )
        if runtime_config.calibration_gate is not None
        else None
    )
    pipeline = CraftWorkshopRerankPipeline(
        config=runtime_config,
        db_path=data_root / "workshop_rank_audit.sqlite3",
        snapshot_dir=data_root / "snapshots",
        calibration_gate=calibration_gate,
    )
    return CraftWorkshopHttpServer((host, port), pipeline, calibration_gate=calibration_gate)
