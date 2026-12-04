from __future__ import annotations

import os
from pathlib import Path
import sys

from .cli import main as run_cli_main


def resolve_default_args(raw_argv: list[str]) -> list[str]:
    if raw_argv:
        return raw_argv
    host = os.environ.get("CRAFT_RERANK_HOST", "0.0.0.0")
    port = os.environ.get("CRAFT_RERANK_PORT", "8000")
    config_dir = os.environ.get("CRAFT_RERANK_CONFIG_DIR", "configs")
    data_dir = os.environ.get("CRAFT_RERANK_DATA_DIR", "data")
    return [
        "serve",
        "--host",
        host,
        "--port",
        port,
        "--config-dir",
        str(Path(config_dir)),
        "--data-dir",
        str(Path(data_dir)),
    ]


def launch() -> int:
    effective_args = resolve_default_args(sys.argv[1:])
    return run_cli_main(effective_args)


if __name__ == "__main__":
    raise SystemExit(launch())
