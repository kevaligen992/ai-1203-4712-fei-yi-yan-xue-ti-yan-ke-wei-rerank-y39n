from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

from craft_workshop_rerank.cli import main as cli_main
from craft_workshop_rerank.http_api import build_http_server

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestHttpApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp_dir.name)
        self.server = build_http_server(
            host="127.0.0.1",
            port=0,
            config_dir=PROJECT_ROOT / "configs",
            data_dir=self.data_dir,
            rules_file=PROJECT_ROOT / "sample_data/coldstart_floor_rules.json",
        )
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3.0)
        self._tmp_dir.cleanup()

    def _get_json(self, path: str) -> tuple[int, dict[str, object]]:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, payload: dict[str, object]) -> tuple[int, dict[str, object]]:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=encoded,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post_json_allow_error(
        self, path: str, payload: dict[str, object]
    ) -> tuple[int, dict[str, object]]:
        encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=encoded,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read().decode("utf-8"))

    def test_healthz_and_routes_endpoints(self) -> None:
        status_h, body_h = self._get_json("/healthz")
        self.assertEqual(status_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["journal_mode"], "wal")
        self.assertTrue(body_h["calibration_gate"]["gate_active"])
        status_r, body_r = self._get_json("/routes")
        self.assertEqual(status_r, 200)
        route_paths = {item["path"] for item in body_r["routes"]}
        self.assertIn("/api/pipeline/rerank", route_paths)
        self.assertIn("/api/budget/allocate", route_paths)
        self.assertIn("/api/audit/replay", route_paths)
        self.assertIn("/api/calibration/publish", route_paths)
        self.assertIn("/api/calibration/coverage", route_paths)

    def test_pipeline_rerank_and_audit_replay_via_http(self) -> None:
        payload = json.loads((PROJECT_ROOT / "sample_data/weekend_craft_slots.json").read_text(encoding="utf-8"))
        payload["run_id"] = "RUN-HTTP-001"
        payload["total_exposure_slots"] = 127
        status, result = self._post_json("/api/pipeline/rerank", payload)
        self.assertEqual(status, 200)
        self.assertEqual(result["run_id"], "RUN-HTTP-001")
        self.assertTrue(result["budget_report"]["conservation_verified"])
        self.assertEqual(result["budget_report"]["allocated_total"], 127)
        status_list, runs_body = self._get_json("/api/audit/runs?limit=5")
        self.assertEqual(status_list, 200)
        self.assertEqual(runs_body["runs"][0]["run_id"], "RUN-HTTP-001")
        status_rep, replay_body = self._get_json("/api/audit/replay?run_id=RUN-HTTP-001")
        self.assertEqual(status_rep, 200)
        self.assertEqual(replay_body["status_code"], "REPLAY_VERIFIED")

    def test_budget_and_urgency_endpoints_handle_extreme_inputs(self) -> None:
        budget_payload = json.loads((PROJECT_ROOT / "sample_data/street_booth_budgets.json").read_text(encoding="utf-8"))
        status_b, body_b = self._post_json("/api/budget/allocate", budget_payload)
        self.assertEqual(status_b, 200)
        self.assertEqual(body_b["allocated_total"], 127)
        status_u, body_u = self._post_json(
            "/api/urgency/score",
            {"slot_ids": ["S1", "S2", "S3"], "raw_logits": [500.0, 499.0, -500.0]},
        )
        self.assertEqual(status_u, 200)
        self.assertAlmostEqual(body_u["softmax_sum"], 1.0, places=6)

    def test_unknown_route_returns_404(self) -> None:
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(f"{self.base_url}/api/does-not-exist", timeout=5)
        self.assertEqual(ctx.exception.code, 404)

    def test_calibration_gate_lifecycle_via_http_with_withdrawal_and_board_pin(self) -> None:
        samples_payload = json.loads(
            (PROJECT_ROOT / "sample_data/calibration_click_samples.json").read_text(encoding="utf-8")
        )
        status, ingest = self._post_json(
            "/api/calibration/samples/ingest",
            {"samples": samples_payload["samples"]},
        )
        self.assertEqual(status, 200)
        self.assertEqual(ingest["total_sample_count"], len(samples_payload["samples"]))

        # 同工坊跨拟合/验收两群 -> 400 拒绝。
        bad_status, bad_body = self._post_json_allow_error(
            "/api/calibration/samples/ingest",
            {
                "samples": [
                    {
                        "sample_id": "S-LEAK-H1",
                        "workshop_id": "WS-FIT-01",
                        "board_id": "board_qinghe_weekend",
                        "zone_id": "main_lane",
                        "cohort": "acceptance",
                        "logit": 0.8,
                        "label": 1,
                    }
                ]
            },
        )
        self.assertEqual(bad_status, 400)
        self.assertIn("leakage", bad_body["error"])

        status, candidate = self._post_json(
            "/api/calibration/candidate/fit",
            {
                "candidate_version": "ips-temp-v4.0",
                "board_ids": ["board_qinghe_weekend", "board_qinghe_offpeak"],
            },
        )
        self.assertEqual(status, 200)
        self.assertGreater(candidate["fitted_temperature"], 1.0)

        status, verdict_wk = self._post_json(
            "/api/calibration/acceptance/evaluate",
            {"candidate_version": "ips-temp-v4.0", "board_id": "board_qinghe_weekend"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(verdict_wk["status_code"], "ACCEPTANCE_PASSED")
        status, verdict_op = self._post_json(
            "/api/calibration/acceptance/evaluate",
            {"candidate_version": "ips-temp-v4.0", "board_id": "board_qinghe_offpeak"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(verdict_op["status_code"], "ACCEPTANCE_HOLD")

        # 发布回执：热门榜放行新版，冷门样本不足的榜回退基线。
        status, publish = self._post_json(
            "/api/calibration/publish",
            {"candidate_version": "ips-temp-v4.0"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(publish["status_code"], "PARTIALLY_RELEASED")
        by_board = {item["board_id"]: item for item in publish["board_decisions"]}
        self.assertEqual(by_board["board_qinghe_weekend"]["effective_version"], "ips-temp-v4.0")
        self.assertEqual(by_board["board_qinghe_offpeak"]["effective_version"], "ips-temp-v3.1")

        status, coverage = self._get_json(
            "/api/calibration/coverage?board_id=board_qinghe_weekend&candidate_version=ips-temp-v4.0"
        )
        self.assertEqual(status, 200)
        self.assertTrue(coverage["new_version_active"])

        # 样本撤回与发布并发：失效验收结论不得放行新版（409）。
        status, _ = self._post_json(
            "/api/calibration/samples/withdraw",
            {"sample_ids": ["ACC-WK-ML-H00", "ACC-WK-ML-H01"]},
        )
        self.assertEqual(status, 200)
        blocked_status, blocked = self._post_json_allow_error(
            "/api/calibration/publish",
            {"candidate_version": "ips-temp-v4.0", "board_ids": ["board_qinghe_weekend"]},
        )
        self.assertEqual(blocked_status, 409)
        self.assertIn("ACCEPTANCE_VERDICT_STALE", blocked["board_decisions"][0]["reason_codes"])
        status, stale_coverage = self._get_json(
            "/api/calibration/coverage?board_id=board_qinghe_weekend&candidate_version=ips-temp-v4.0"
        )
        self.assertEqual(stale_coverage["effective_version"], "ips-temp-v3.1")

    def test_pipeline_rerank_with_board_id_pins_one_calibration_for_ranking_booth_and_audit(self) -> None:
        samples_payload = json.loads(
            (PROJECT_ROOT / "sample_data/calibration_click_samples.json").read_text(encoding="utf-8")
        )
        self._post_json("/api/calibration/samples/ingest", {"samples": samples_payload["samples"]})
        self._post_json(
            "/api/calibration/candidate/fit",
            {
                "candidate_version": "ips-temp-v4.0",
                "board_ids": ["board_qinghe_weekend", "board_qinghe_offpeak"],
            },
        )
        self._post_json(
            "/api/calibration/acceptance/evaluate",
            {"candidate_version": "ips-temp-v4.0", "board_id": "board_qinghe_weekend"},
        )
        self._post_json(
            "/api/calibration/acceptance/evaluate",
            {"candidate_version": "ips-temp-v4.0", "board_id": "board_qinghe_offpeak"},
        )
        self._post_json("/api/calibration/publish", {"candidate_version": "ips-temp-v4.0"})

        payload = json.loads((PROJECT_ROOT / "sample_data/weekend_craft_slots.json").read_text(encoding="utf-8"))
        payload["run_id"] = "RUN-HTTP-PIN-01"
        payload["board_id"] = "board_qinghe_weekend"
        payload["total_exposure_slots"] = 127
        status, result = self._post_json("/api/pipeline/rerank", payload)
        self.assertEqual(status, 200)
        # 名次（debias 版本）、审计记录、钉版回执三者版本完全一致。
        self.assertEqual(result["effective_calibration_version"], "ips-temp-v4.0")
        self.assertEqual(result["debias_summary"]["propensity_param_version"], "ips-temp-v4.0")
        self.assertEqual(result["audit_record"]["propensity_param_version"], "ips-temp-v4.0")
        self.assertEqual(result["audit_record"]["board_id"], "board_qinghe_weekend")
        pin_digest = result["calibration_pin"]["pin_digest"]
        self.assertEqual(result["audit_record"]["calibration_pin_digest"], pin_digest)
        status_rep, replay_body = self._get_json("/api/audit/replay?run_id=RUN-HTTP-PIN-01")
        self.assertEqual(status_rep, 200)
        self.assertEqual(replay_body["status_code"], "REPLAY_VERIFIED")

        # 冷门榜整榜回退基线版本。
        payload_cold = dict(payload)
        payload_cold["run_id"] = "RUN-HTTP-PIN-02"
        payload_cold["board_id"] = "board_qinghe_offpeak"
        status, cold_result = self._post_json("/api/pipeline/rerank", payload_cold)
        self.assertEqual(status, 200)
        self.assertEqual(cold_result["effective_calibration_version"], "ips-temp-v3.1")

    def test_cli_rerank_and_validate_subcommands(self) -> None:
        buf_normal = io.StringIO()
        with patch("sys.stdout", buf_normal):
            exit_code = cli_main(
                [
                    "rerank",
                    "--config-dir",
                    str(PROJECT_ROOT / "configs"),
                    "--data-dir",
                    str(self.data_dir / "cli_data"),
                    "--rules-file",
                    str(PROJECT_ROOT / "sample_data/coldstart_floor_rules.json"),
                    "--input",
                    str(PROJECT_ROOT / "sample_data/weekend_craft_slots.json"),
                    "--run-id",
                    "RUN-CLI-TEST",
                ]
            )
        self.assertEqual(exit_code, 0)
        parsed = json.loads(buf_normal.getvalue())
        self.assertEqual(parsed["run_id"], "RUN-CLI-TEST")
        self.assertTrue(parsed["budget_report"]["conservation_verified"])

        buf_dirty = io.StringIO()
        with patch("sys.stdout", buf_dirty):
            exit_dirty = cli_main(
                [
                    "validate",
                    "--config-dir",
                    str(PROJECT_ROOT / "configs"),
                    "--data-dir",
                    str(self.data_dir / "cli_data"),
                    "--input",
                    str(PROJECT_ROOT / "sample_data/corrupted_craft_slots.json"),
                ]
            )
        self.assertEqual(exit_dirty, 0)
        parsed_dirty = json.loads(buf_dirty.getvalue())
        self.assertEqual(parsed_dirty["overlap_conflict_count"], 1)

    def test_cli_calibration_gate_and_board_pinned_rerank(self) -> None:
        common = [
            "--config-dir",
            str(PROJECT_ROOT / "configs"),
            "--data-dir",
            str(self.data_dir / "cli_gate"),
        ]
        samples_file = PROJECT_ROOT / "sample_data" / "calibration_click_samples.json"
        for action, extra in (
            ("ingest", ["--input", str(samples_file)]),
            (
                "fit",
                [
                    "--candidate-version",
                    "ips-temp-v4.0",
                    "--board-ids",
                    "board_qinghe_weekend,board_qinghe_offpeak",
                ],
            ),
            ("acceptance", ["--candidate-version", "ips-temp-v4.0", "--board-id", "board_qinghe_weekend"]),
            ("acceptance", ["--candidate-version", "ips-temp-v4.0", "--board-id", "board_qinghe_offpeak"]),
        ):
            buf = io.StringIO()
            with patch("sys.stdout", buf):
                code = cli_main(["calibration", action, *common, *extra])
            self.assertEqual(code, 0, buf.getvalue())

        buf_pub = io.StringIO()
        with patch("sys.stdout", buf_pub):
            exit_pub = cli_main(
                [
                    "calibration",
                    "publish",
                    *common,
                    "--candidate-version",
                    "ips-temp-v4.0",
                ]
            )
        self.assertEqual(exit_pub, 0)
        publish = json.loads(buf_pub.getvalue())
        self.assertEqual(publish["released_board_ids"], ["board_qinghe_weekend"])

        buf_cov = io.StringIO()
        with patch("sys.stdout", buf_cov):
            exit_cov = cli_main(
                [
                    "calibration",
                    "coverage",
                    *common,
                    "--candidate-version",
                    "ips-temp-v4.0",
                    "--board-id",
                    "board_qinghe_offpeak",
                ]
            )
        self.assertEqual(exit_cov, 0)
        coverage = json.loads(buf_cov.getvalue())
        self.assertEqual(coverage["effective_version"], "ips-temp-v3.1")

        buf_run = io.StringIO()
        with patch("sys.stdout", buf_run):
            exit_run = cli_main(
                [
                    "rerank",
                    *common,
                    "--rules-file",
                    str(PROJECT_ROOT / "sample_data/coldstart_floor_rules.json"),
                    "--input",
                    str(PROJECT_ROOT / "sample_data/weekend_craft_slots.json"),
                    "--run-id",
                    "RUN-CLI-GATE",
                    "--board-id",
                    "board_qinghe_weekend",
                ]
            )
        self.assertEqual(exit_run, 0)
        pinned = json.loads(buf_run.getvalue())
        self.assertEqual(pinned["effective_calibration_version"], "ips-temp-v4.0")
        self.assertEqual(pinned["audit_record"]["propensity_param_version"], "ips-temp-v4.0")


if __name__ == "__main__":
    unittest.main()
