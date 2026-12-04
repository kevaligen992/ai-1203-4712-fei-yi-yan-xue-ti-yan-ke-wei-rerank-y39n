"""生成校准发布闸演示样本（确定性，无随机源）。

设计要点：
- 拟合工坊（WS-FIT-*）与验收工坊（WS-ACC-*）在工坊维度完全不相交；
- 观测 logit 为真实 logit 的 3 倍（过自信），最优温度缩放约 T≈3；
- 周末榜四个片区各 12 条验收样本（>= min_zone_acceptance_samples=8），可通过验收；
- 错峰冷门榜两个片区仅 2~3 条验收样本，触发样本不足整榜回退。
"""
from __future__ import annotations

import json
from pathlib import Path

HIGH_LOGIT = 3.0
LOW_LOGIT = -3.0


def _block(prefix: str, workshop_id: str, board_id: str, zone_id: str, count: int) -> list[dict]:
    # 每组 count 条：半数高 logit（其中 2/3 正例），半数低 logit（其中 1/3 正例）。
    half = count // 2
    high_pos = round(half * 2 / 3)
    low_pos = round(half / 3)
    samples: list[dict] = []
    for idx in range(half):
        samples.append(
            {
                "sample_id": f"{prefix}-H{idx:02d}",
                "workshop_id": workshop_id,
                "board_id": board_id,
                "zone_id": zone_id,
                "cohort": "acceptance" if "ACC" in workshop_id else "fit",
                "logit": HIGH_LOGIT,
                "label": 1 if idx < high_pos else 0,
                "withdrawn": False,
            }
        )
    for idx in range(count - half):
        samples.append(
            {
                "sample_id": f"{prefix}-L{idx:02d}",
                "workshop_id": workshop_id,
                "board_id": board_id,
                "zone_id": zone_id,
                "cohort": "acceptance" if "ACC" in workshop_id else "fit",
                "logit": LOW_LOGIT,
                "label": 1 if idx < low_pos else 0,
                "withdrawn": False,
            }
        )
    return samples


def main() -> None:
    samples: list[dict] = []

    # 拟合群：两个榜各 16 条，分布在不同片区与工坊。
    fit_layout = [
        ("FIT-WK-ML", "WS-FIT-01", "board_qinghe_weekend", "main_lane", 8),
        ("FIT-WK-WA", "WS-FIT-02", "board_qinghe_weekend", "water_alley", 8),
        ("FIT-OP-EA", "WS-FIT-03", "board_qinghe_offpeak", "east_arcade", 8),
        ("FIT-OP-KC", "WS-FIT-04", "board_qinghe_offpeak", "kiln_court", 8),
    ]
    for prefix, workshop, board, zone, count in fit_layout:
        samples.extend(_block(prefix, workshop, board, zone, count))

    # 验收群（周末榜）：四个片区各 12 条，样本充足。
    weekend_layout = [
        ("ACC-WK-ML", "WS-ACC-WK-ML", "board_qinghe_weekend", "main_lane"),
        ("ACC-WK-WA", "WS-ACC-WK-WA", "board_qinghe_weekend", "water_alley"),
        ("ACC-WK-EA", "WS-ACC-WK-EA", "board_qinghe_weekend", "east_arcade"),
        ("ACC-WK-KC", "WS-ACC-WK-KC", "board_qinghe_weekend", "kiln_court"),
    ]
    for prefix, workshop, board, zone in weekend_layout:
        samples.extend(_block(prefix, workshop, board, zone, 12))

    # 验收群（错峰冷门榜）：仅 2~3 条，样本不足。
    samples.extend(_block("ACC-OP-EA", "WS-ACC-OP-EA", "board_qinghe_offpeak", "east_arcade", 3))
    samples.extend(_block("ACC-OP-KC", "WS-ACC-OP-KC", "board_qinghe_offpeak", "kiln_court", 2))

    payload = {
        "dataset_version": "calibration-click-samples-v1",
        "description": "Deterministic fit/acceptance split for calibration release gate demos.",
        "samples": samples,
    }
    target = Path(__file__).resolve().parents[1] / "sample_data" / "calibration_click_samples.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(samples)} samples to {target}")


if __name__ == "__main__":
    main()
