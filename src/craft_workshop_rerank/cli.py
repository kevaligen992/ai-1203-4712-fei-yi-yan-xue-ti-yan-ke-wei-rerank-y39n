from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .config_loader import build_calibration_gate, load_coldstart_rules_file, load_runtime_config
from .http_api import build_http_server
from .pipeline import CraftWorkshopRerankPipeline


def _load_json_input(path_str: str) -> dict[str, object]:
    input_path = Path(path_str)
    if not input_path.is_file():
        raise FileNotFoundError(f"input JSON file does not exist: {input_path}")
    return json.loads(input_path.read_text(encoding="utf-8"))


def _build_pipeline(args: argparse.Namespace) -> CraftWorkshopRerankPipeline:
    rules_file = getattr(args, "rules_file", None)
    runtime_config = load_runtime_config(config_dir=args.config_dir, rules_file=rules_file)
    data_root = Path(args.data_dir)
    calibration_gate = (
        build_calibration_gate(
            config=runtime_config,
            state_path=data_root / "calibration_release_gate.json",
        )
        if runtime_config.calibration_gate is not None
        else None
    )
    return CraftWorkshopRerankPipeline(
        config=runtime_config,
        db_path=data_root / "workshop_rank_audit.sqlite3",
        snapshot_dir=data_root / "snapshots",
        calibration_gate=calibration_gate,
    )


def _cmd_rerank(args: argparse.Namespace) -> int:
    pipeline = _build_pipeline(args)
    slot_payload = _load_json_input(args.input)
    custom_rules = None
    custom_rule_ver = None
    if args.rules_file:
        custom_rule_ver, custom_rules = load_coldstart_rules_file(Path(args.rules_file))
    output = pipeline.execute(
        slot_payload=slot_payload,
        custom_rules=custom_rules,
        custom_rule_version=custom_rule_ver,
        top_k=args.top_k,
        total_exposure_budget=args.total_exposure,
        run_id=args.run_id,
        board_id=args.board_id,
    )
    print(json.dumps(output.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _cmd_calibration(args: argparse.Namespace) -> int:
    pipeline = _build_pipeline(args)
    gate = pipeline.calibration_gate
    if gate is None:
        raise FileNotFoundError(
            "calibration gate unavailable: calibration_gate.json missing under config directory"
        )
    action = args.gate_action
    if action == "state":
        print(json.dumps(gate.snapshot_state(), ensure_ascii=False, indent=2))
        return 0
    if action == "ingest":
        payload = _load_json_input(args.input)
        samples = payload.get("samples", payload)
        if not isinstance(samples, list):
            raise ValueError("calibration ingest input must contain a samples list")
        report = gate.ingest_samples(samples)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if action == "withdraw":
        payload = _load_json_input(args.input)
        sample_ids = payload.get("sample_ids", [])
        report = gate.withdraw_samples([str(item) for item in sample_ids])
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    if action == "fit":
        candidate = gate.fit_candidate(
            candidate_version=args.candidate_version,
            board_ids=[str(item) for item in args.board_ids.split(",") if item],
        )
        print(json.dumps(candidate.to_dict(), ensure_ascii=False, indent=2))
        return 0
    if action == "acceptance":
        verdict = gate.evaluate_acceptance(
            candidate_version=args.candidate_version,
            board_id=args.board_id,
        )
        print(json.dumps(verdict.to_dict(), ensure_ascii=False, indent=2))
        return 0
    if action == "publish":
        board_ids = [str(item) for item in args.board_ids.split(",") if item] if args.board_ids else None
        decision = gate.publish_candidate(
            candidate_version=args.candidate_version,
            board_ids=board_ids,
        )
        print(json.dumps(decision.to_dict(), ensure_ascii=False, indent=2))
        return 0 if decision.status_code != "RELEASE_BLOCKED" else 2
    if action == "coverage":
        candidate_version = args.candidate_version or (
            gate.state.active_candidate_version or gate.state.active_version
        )
        decision = gate.resolve_coverage(candidate_version, args.board_id)
        print(json.dumps(decision.to_dict(), ensure_ascii=False, indent=2))
        return 0
    raise ValueError(f"unknown calibration gate action: {action}")


def _cmd_validate(args: argparse.Namespace) -> int:
    pipeline = _build_pipeline(args)
    slot_payload = _load_json_input(args.input)
    load_report = pipeline.loader.load_slots(slot_payload)
    print(json.dumps(load_report.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _cmd_budget(args: argparse.Namespace) -> int:
    pipeline = _build_pipeline(args)
    plan_payload = _load_json_input(args.input)
    total_budget = int(plan_payload.get("total_exposure_slots", pipeline.config.default_total_exposure_slots))
    weights = {str(key): float(val) for key, val in (plan_payload.get("category_weights") or {}).items()}
    floors = {str(key): int(val) for key, val in (plan_payload.get("category_min_floors") or {}).items()}
    report = pipeline.budget_book.allocate_category_plan(
        category_weights=weights,
        category_min_floors=floors,
        total_budget=total_budget,
        plan_id=str(plan_payload.get("plan_id") or "cli-budget-plan"),
    )
    print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    pipeline = _build_pipeline(args)
    if args.replay:
        verification = pipeline.audit_service.verify_replay(args.replay)
        print(json.dumps(verification.to_dict(), ensure_ascii=False, indent=2))
        return 0 if verification.digest_matched else 1
    runs = pipeline.audit_service.list_runs(limit=args.limit)
    print(json.dumps({"runs": [entry.to_dict() for entry in runs]}, ensure_ascii=False, indent=2))
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    server = build_http_server(
        host=args.host,
        port=args.port,
        config_dir=args.config_dir,
        data_dir=args.data_dir,
        rules_file=args.rules_file,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="craft-workshop-rerank",
        description="Weekend heritage craft workshop slot reranking engine CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common_flags(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--config-dir", default="configs", help="Directory containing policy and calibration JSON configs.")
        subparser.add_argument("--data-dir", default="data", help="Directory for SQLite WAL audit database and JSON snapshots.")
        subparser.add_argument("--rules-file", default=None, help="Optional cold-start floor rules JSON file.")

    rerank_parser = subparsers.add_parser("rerank", help="Run full reranking pipeline on a slot pool JSON.")
    add_common_flags(rerank_parser)
    rerank_parser.add_argument("--input", required=True, help="Path to craft workshop slot pool JSON.")
    rerank_parser.add_argument("--top-k", type=int, default=None, help="Override Top-K ranked slot count.")
    rerank_parser.add_argument("--total-exposure", type=int, default=None, help="Override total exposure budget slots.")
    rerank_parser.add_argument("--run-id", default=None, help="Optional explicit run identifier.")
    rerank_parser.add_argument(
        "--board-id",
        default=None,
        help="Board identifier to pin the calibration version for this publication run.",
    )
    rerank_parser.set_defaults(handler=_cmd_rerank)

    validate_parser = subparsers.add_parser("validate", help="Validate slot pool and detect overlapping schedule versions.")
    add_common_flags(validate_parser)
    validate_parser.add_argument("--input", required=True, help="Path to craft workshop slot pool JSON.")
    validate_parser.set_defaults(handler=_cmd_validate)

    budget_parser = subparsers.add_parser("budget", help="Allocate booth exposure budget with largest-remainder conservation.")
    add_common_flags(budget_parser)
    budget_parser.add_argument("--input", required=True, help="Path to street booth budget JSON.")
    budget_parser.set_defaults(handler=_cmd_budget)

    audit_parser = subparsers.add_parser("audit", help="List audited runs or verify replay integrity.")
    add_common_flags(audit_parser)
    audit_parser.add_argument("--limit", type=int, default=10, help="Number of recent runs to list.")
    audit_parser.add_argument("--replay", default=None, help="Run ID to verify against atomic JSON snapshot.")
    audit_parser.set_defaults(handler=_cmd_audit)

    serve_parser = subparsers.add_parser("serve", help="Start stdlib ThreadingHTTPServer API.")
    add_common_flags(serve_parser)
    serve_parser.add_argument("--host", default="0.0.0.0", help="Bind host address.")
    serve_parser.add_argument("--port", type=int, default=8000, help="Bind port number.")
    serve_parser.set_defaults(handler=_cmd_serve)

    calibration_parser = subparsers.add_parser(
        "calibration",
        help="Operate the click-rate calibration release gate (ingest/withdraw/fit/acceptance/publish/coverage/state).",
    )
    add_common_flags(calibration_parser)
    calibration_parser.add_argument(
        "gate_action",
        choices=("ingest", "withdraw", "fit", "acceptance", "publish", "coverage", "state"),
        help="Release gate lifecycle action.",
    )
    calibration_parser.add_argument("--input", default=None, help="JSON file for ingest/withdraw payloads.")
    calibration_parser.add_argument("--candidate-version", default=None, help="New calibration candidate version id.")
    calibration_parser.add_argument("--board-id", default=None, help="Board id for acceptance/coverage actions.")
    calibration_parser.add_argument(
        "--board-ids",
        default=None,
        help="Comma-separated board ids for fit/publish actions.",
    )
    calibration_parser.set_defaults(handler=_cmd_calibration)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else sys.argv[1:])
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
