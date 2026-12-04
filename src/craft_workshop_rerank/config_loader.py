from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

from .artisan_debias_scorer import PropensityCalibrationParams
from .coldstart_floor_ctl import ColdStartFloorRule
from .countdown_urgency import UrgencyModelConfig
from .craft_mmr_reranker import MmrConfig


@dataclass(frozen=True)
class RuntimeConfigBundle:
    policy_version: str
    policy_hash: str
    coldstart_rule_version: str
    propensity_params: PropensityCalibrationParams
    mmr_config: MmrConfig
    urgency_config: UrgencyModelConfig
    allowed_craft_categories: tuple[str, ...]
    coldstart_open_days_threshold: int
    coldstart_impressions_threshold: int
    default_total_exposure_slots: int
    default_coldstart_rules: tuple[ColdStartFloorRule, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "policy_version": self.policy_version,
            "policy_hash": self.policy_hash,
            "coldstart_rule_version": self.coldstart_rule_version,
            "propensity_param_version": self.propensity_params.propensity_param_version,
            "top_k": self.mmr_config.top_k,
            "mmr_lambda": self.mmr_config.mmr_lambda,
            "default_total_exposure_slots": self.default_total_exposure_slots,
            "allowed_craft_categories": list(self.allowed_craft_categories),
            "default_rule_count": len(self.default_coldstart_rules),
        }


def _load_json_object(file_path: Path) -> dict[str, Any]:
    if not file_path.is_file():
        raise FileNotFoundError(f"required config file not found: {file_path}")
    parsed = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"config file must contain a JSON object: {file_path}")
    return parsed


def compute_config_hash(policy_data: dict[str, Any], propensity_data: dict[str, Any]) -> str:
    combined = {"policy": policy_data, "propensity": propensity_data}
    serialized = json.dumps(combined, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:16]


def load_coldstart_rules_file(rules_path: Path) -> tuple[str, tuple[ColdStartFloorRule, ...]]:
    payload = _load_json_object(rules_path)
    rule_version = str(payload.get("rule_version") or "coldstart-floor-custom")
    raw_rules = payload.get("rules")
    if not isinstance(raw_rules, list):
        raise ValueError(f"rules field must be a list in {rules_path}")
    parsed_rules = tuple(ColdStartFloorRule.from_dict(item) for item in raw_rules)
    return rule_version, parsed_rules


def _default_builtin_rules() -> tuple[ColdStartFloorRule, ...]:
    return (
        ColdStartFloorRule(
            rule_id="CS-RULE-NATIONAL-01",
            rule_name="国家级非遗新工坊首屏前三保底",
            priority=95,
            match_heritage_tiers=("national",),
            match_street_sectors=(),
            match_craft_categories=(),
            max_open_days=30,
            max_impressions=200,
            guaranteed_top_rank=3,
            min_exposure_floor=16,
            score_boost=0.20,
        ),
        ColdStartFloorRule(
            rule_id="CS-RULE-DYE-CRAFT-03",
            rule_name="扎染与漆艺冷启特色扶持",
            priority=80,
            match_heritage_tiers=("national", "provincial"),
            match_street_sectors=(),
            match_craft_categories=("tie_dye", "lacquerware"),
            max_open_days=45,
            max_impressions=260,
            guaranteed_top_rank=4,
            min_exposure_floor=12,
            score_boost=0.16,
        ),
        ColdStartFloorRule(
            rule_id="CS-RULE-MAINLANE-02",
            rule_name="主巷新入驻工坊保底位",
            priority=70,
            match_heritage_tiers=("national", "provincial", "municipal"),
            match_street_sectors=("main_lane",),
            match_craft_categories=(),
            max_open_days=45,
            max_impressions=300,
            guaranteed_top_rank=5,
            min_exposure_floor=10,
            score_boost=0.12,
        ),
        ColdStartFloorRule(
            rule_id="CS-RULE-GENERAL-04",
            rule_name="新工坊通用冷启保底",
            priority=40,
            match_heritage_tiers=("national", "provincial", "municipal"),
            match_street_sectors=(),
            match_craft_categories=(),
            max_open_days=45,
            max_impressions=300,
            guaranteed_top_rank=7,
            min_exposure_floor=8,
            score_boost=0.08,
        ),
    )


def load_runtime_config(
    config_dir: str | Path = "configs",
    rules_file: str | Path | None = None,
) -> RuntimeConfigBundle:
    base_dir = Path(config_dir)
    policy_data = _load_json_object(base_dir / "rerank_policy.json")
    propensity_data = _load_json_object(base_dir / "propensity_calibration.json")
    propensity_params = PropensityCalibrationParams.from_dict(propensity_data)
    mmr_config = MmrConfig.from_dict(policy_data)
    urgency_config = UrgencyModelConfig.from_dict(policy_data)
    policy_version = str(policy_data["policy_version"])
    coldstart_rule_version = str(policy_data["coldstart_rule_version"])
    allowed_categories = tuple(str(cat) for cat in policy_data.get("allowed_craft_categories", []))
    if rules_file is not None:
        loaded_version, loaded_rules = load_coldstart_rules_file(Path(rules_file))
        coldstart_rule_version = loaded_version
    else:
        loaded_rules = _default_builtin_rules()
    return RuntimeConfigBundle(
        policy_version=policy_version,
        policy_hash=compute_config_hash(policy_data, propensity_data),
        coldstart_rule_version=coldstart_rule_version,
        propensity_params=propensity_params,
        mmr_config=mmr_config,
        urgency_config=urgency_config,
        allowed_craft_categories=allowed_categories,
        coldstart_open_days_threshold=int(policy_data.get("coldstart_open_days_threshold", 45)),
        coldstart_impressions_threshold=int(policy_data.get("coldstart_impressions_threshold", 300)),
        default_total_exposure_slots=int(policy_data.get("default_total_exposure_slots", 120)),
        default_coldstart_rules=loaded_rules,
    )
