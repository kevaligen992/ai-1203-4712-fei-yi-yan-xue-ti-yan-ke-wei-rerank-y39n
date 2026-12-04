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

    def test_healthz_and_routes_endpoints(self) -> None:
        status_h, body_h = self._get_json("/healthz")
        self.assertEqual(status_h, 200)
        self.assertEqual(body_h["status"], "ok")
        self.assertEqual(body_h["journal_mode"], "wal")
        status_r, body_r = self._get_json("/routes")
        self.assertEqual(status_r, 200)
        route_paths = {item["path"] for item in body_r["routes"]}
        self.assertIn("/api/pipeline/rerank", route_paths)
        self.assertIn("/api/budget/allocate", route_paths)
        self.assertIn("/api/audit/replay", route_paths)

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


if __name__ == "__main__":
    unittest.main()
