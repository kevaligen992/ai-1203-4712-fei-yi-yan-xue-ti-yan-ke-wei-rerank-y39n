from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Iterable, Sequence

from .contracts import (
    IntervalMode,
    QuarantinedSlotRecord,
    ScheduleOverlapConflict,
    SlotLoadReport,
    WorkshopSessionSlot,
)

REQUIRED_SLOT_FIELDS = (
    "slot_id",
    "workshop_id",
    "workshop_name",
    "session_code",
    "craft_category",
    "heritage_tier",
    "street_sector",
    "schedule_version",
    "effective_start",
    "effective_end",
    "capacity_seats",
    "remaining_seats",
    "unit_price_yuan",
    "bm25_lexical_score",
    "semantic_cosine_score",
    "craft_affinity_score",
)

VALID_HERITAGE_TIERS = frozenset({"national", "provincial", "municipal"})


def parse_iso_timestamp(raw_value: Any) -> datetime:
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise ValueError("timestamp must be a non-empty ISO-8601 string")
    cleaned = raw_value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    parsed = datetime.fromisoformat(cleaned)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def _parse_finite_float(raw_value: Any, field_name: str) -> float:
    if isinstance(raw_value, bool):
        raise ValueError(f"{field_name} must be numeric, not boolean")
    try:
        numeric = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} is not a valid float: {raw_value!r}") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite, got {raw_value!r}")
    return numeric


def _parse_int(raw_value: Any, field_name: str) -> int:
    if isinstance(raw_value, bool):
        raise ValueError(f"{field_name} must be integer, not boolean")
    if isinstance(raw_value, int):
        return raw_value
    if isinstance(raw_value, float) and raw_value.is_integer():
        return int(raw_value)
    if isinstance(raw_value, str) and raw_value.strip():
        return int(raw_value.strip())
    raise ValueError(f"{field_name} is not a valid integer: {raw_value!r}")


def _parse_interval_mode(raw_value: Any) -> IntervalMode:
    if raw_value is None or raw_value == "":
        return IntervalMode.HALF_OPEN
    normalized = str(raw_value).strip().lower()
    for mode in IntervalMode:
        if mode.value == normalized:
            return mode
    raise ValueError(f"unsupported interval_mode: {raw_value!r}")


def check_interval_overlap(
    left_start: datetime,
    left_end: datetime,
    left_mode: IntervalMode,
    right_start: datetime,
    right_end: datetime,
    right_mode: IntervalMode,
) -> tuple[bool, datetime | None, datetime | None, str]:
    overlap_start = max(left_start, right_start)
    overlap_end = min(left_end, right_end)
    if overlap_start < overlap_end:
        return True, overlap_start, overlap_end, "strict_interior_overlap"
    if overlap_start == overlap_end:
        left_contains_start = left_mode in (IntervalMode.HALF_OPEN, IntervalMode.CLOSED)
        left_contains_end = left_mode == IntervalMode.CLOSED
        right_contains_start = right_mode in (IntervalMode.HALF_OPEN, IntervalMode.CLOSED)
        right_contains_end = right_mode == IntervalMode.CLOSED
        left_has_point = (
            (overlap_start == left_start and left_contains_start)
            or (overlap_start == left_end and left_contains_end)
        )
        right_has_point = (
            (overlap_start == right_start and right_contains_start)
            or (overlap_start == right_end and right_contains_end)
        )
        if left_has_point and right_has_point:
            return True, overlap_start, overlap_end, "closed_endpoint_touch"
    return False, None, None, "disjoint"


class SessionSlotLoaderService:
    def __init__(
        self,
        allowed_categories: Iterable[str],
        quarantine_overlapping_versions: bool = True,
    ) -> None:
        self._allowed_categories = frozenset(str(cat).strip() for cat in allowed_categories)
        self._quarantine_overlapping = quarantine_overlapping_versions

    def _parse_single_slot(
        self,
        raw_index: int,
        raw_item: Any,
        reference_dt: datetime,
    ) -> tuple[WorkshopSessionSlot | None, QuarantinedSlotRecord | None]:
        if not isinstance(raw_item, dict):
            return None, QuarantinedSlotRecord(
                raw_index=raw_index,
                slot_id=f"ROW-{raw_index}",
                reason_code="MALFORMED_RECORD",
                detail="slot payload must be a JSON object",
            )
        slot_id = str(raw_item.get("slot_id") or f"ROW-{raw_index}").strip()
        missing_fields = [
            field_name
            for field_name in REQUIRED_SLOT_FIELDS
            if field_name not in raw_item or raw_item[field_name] is None or raw_item[field_name] == ""
        ]
        if missing_fields:
            return None, QuarantinedSlotRecord(
                raw_index=raw_index,
                slot_id=slot_id,
                reason_code="MISSING_REQUIRED_FIELD",
                detail=f"missing fields: {', '.join(missing_fields)}",
            )
        craft_category = str(raw_item["craft_category"]).strip()
        if self._allowed_categories and craft_category not in self._allowed_categories:
            return None, QuarantinedSlotRecord(
                raw_index=raw_index,
                slot_id=slot_id,
                reason_code="UNKNOWN_CRAFT_CATEGORY",
                detail=f"craft_category {craft_category!r} not in allowed taxonomy",
            )
        heritage_tier = str(raw_item["heritage_tier"]).strip().lower()
        if heritage_tier not in VALID_HERITAGE_TIERS:
            return None, QuarantinedSlotRecord(
                raw_index=raw_index,
                slot_id=slot_id,
                reason_code="INVALID_HERITAGE_TIER",
                detail=f"heritage_tier {heritage_tier!r} must be one of {sorted(VALID_HERITAGE_TIERS)}",
            )
        try:
            effective_start = parse_iso_timestamp(raw_item["effective_start"])
            effective_end = parse_iso_timestamp(raw_item["effective_end"])
            interval_mode = _parse_interval_mode(raw_item.get("interval_mode"))
            if effective_end <= effective_start:
                raise ValueError("effective_end must be strictly later than effective_start")
            capacity_seats = _parse_int(raw_item["capacity_seats"], "capacity_seats")
            remaining_seats = _parse_int(raw_item["remaining_seats"], "remaining_seats")
            if capacity_seats <= 0:
                raise ValueError("capacity_seats must be positive")
            if remaining_seats < 0 or remaining_seats > capacity_seats:
                raise ValueError("remaining_seats must be within [0, capacity_seats]")
            unit_price_yuan = _parse_finite_float(raw_item["unit_price_yuan"], "unit_price_yuan")
            if unit_price_yuan <= 0.0:
                raise ValueError("unit_price_yuan must be positive")
            duration_minutes = _parse_int(
                raw_item.get("duration_minutes", int((effective_end - effective_start).total_seconds() // 60)),
                "duration_minutes",
            )
            if duration_minutes <= 0:
                raise ValueError("duration_minutes must be positive")
            default_countdown = (effective_start - reference_dt).total_seconds() / 60.0
            minutes_to_start = _parse_finite_float(
                raw_item.get("minutes_to_start", default_countdown),
                "minutes_to_start",
            )
            open_days = _parse_int(raw_item.get("open_days", 0), "open_days")
            if open_days < 0:
                raise ValueError("open_days cannot be negative")
            impressions = _parse_int(raw_item.get("historical_impressions", 0), "historical_impressions")
            clicks = _parse_int(raw_item.get("historical_clicks", 0), "historical_clicks")
            if impressions < 0 or clicks < 0 or clicks > impressions:
                raise ValueError("historical clicks/impressions violate 0 <= clicks <= impressions")
            slot_pos = _parse_int(raw_item.get("historical_slot_pos", 1), "historical_slot_pos")
            if slot_pos < 1:
                raise ValueError("historical_slot_pos must be >= 1")
            bm25_score = _parse_finite_float(raw_item["bm25_lexical_score"], "bm25_lexical_score")
            cosine_score = _parse_finite_float(raw_item["semantic_cosine_score"], "semantic_cosine_score")
            if cosine_score < -1.0 or cosine_score > 1.0:
                raise ValueError("semantic_cosine_score must lie within [-1.0, 1.0]")
            affinity_score = _parse_finite_float(raw_item["craft_affinity_score"], "craft_affinity_score")
            raw_vec = raw_item.get("feature_vector", [0.5, 0.5, 0.5, 0.5])
            if not isinstance(raw_vec, Sequence) or isinstance(raw_vec, (str, bytes)) or not raw_vec:
                raise ValueError("feature_vector must be a non-empty numeric sequence")
            feature_vector = tuple(
                _parse_finite_float(component, f"feature_vector[{comp_idx}]")
                for comp_idx, component in enumerate(raw_vec)
            )
            relevance_grade = _parse_int(raw_item.get("relevance_grade", 0), "relevance_grade")
        except ValueError as exc:
            return None, QuarantinedSlotRecord(
                raw_index=raw_index,
                slot_id=slot_id,
                reason_code="INVALID_FIELD_VALUE",
                detail=str(exc),
            )
        parsed_slot = WorkshopSessionSlot(
            slot_id=slot_id,
            workshop_id=str(raw_item["workshop_id"]).strip(),
            workshop_name=str(raw_item["workshop_name"]).strip(),
            session_code=str(raw_item["session_code"]).strip(),
            craft_category=craft_category,
            heritage_tier=heritage_tier,
            street_sector=str(raw_item["street_sector"]).strip(),
            schedule_version=str(raw_item["schedule_version"]).strip(),
            effective_start=effective_start,
            effective_end=effective_end,
            interval_mode=interval_mode,
            minutes_to_start=minutes_to_start,
            duration_minutes=duration_minutes,
            capacity_seats=capacity_seats,
            remaining_seats=remaining_seats,
            unit_price_yuan=unit_price_yuan,
            open_days=open_days,
            historical_impressions=impressions,
            historical_clicks=clicks,
            historical_slot_pos=slot_pos,
            bm25_lexical_score=bm25_score,
            semantic_cosine_score=cosine_score,
            craft_affinity_score=affinity_score,
            feature_vector=feature_vector,
            relevance_grade=relevance_grade,
        )
        return parsed_slot, None

    def detect_schedule_overlaps(
        self,
        parsed_slots: Sequence[WorkshopSessionSlot],
    ) -> tuple[list[ScheduleOverlapConflict], set[str]]:
        grouped: dict[tuple[str, str], list[WorkshopSessionSlot]] = {}
        for slot in parsed_slots:
            grouped.setdefault(slot.schedule_group_key, []).append(slot)
        conflicts: list[ScheduleOverlapConflict] = []
        conflicting_slot_ids: set[str] = set()
        for group_key in sorted(grouped.keys()):
            group_slots = sorted(
                grouped[group_key],
                key=lambda item: (item.effective_start, item.effective_end, item.schedule_version, item.slot_id),
            )
            total_in_group = len(group_slots)
            for left_idx in range(total_in_group):
                left_slot = group_slots[left_idx]
                for right_idx in range(left_idx + 1, total_in_group):
                    right_slot = group_slots[right_idx]
                    overlaps, ov_start, ov_end, relation = check_interval_overlap(
                        left_slot.effective_start,
                        left_slot.effective_end,
                        left_slot.interval_mode,
                        right_slot.effective_start,
                        right_slot.effective_end,
                        right_slot.interval_mode,
                    )
                    if overlaps and ov_start is not None and ov_end is not None:
                        conflicts.append(
                            ScheduleOverlapConflict(
                                workshop_id=left_slot.workshop_id,
                                session_code=left_slot.session_code,
                                left_slot_id=left_slot.slot_id,
                                left_version=left_slot.schedule_version,
                                right_slot_id=right_slot.slot_id,
                                right_version=right_slot.schedule_version,
                                overlap_start=ov_start.isoformat(),
                                overlap_end=ov_end.isoformat(),
                                boundary_relation=relation,
                            )
                        )
                        conflicting_slot_ids.add(left_slot.slot_id)
                        conflicting_slot_ids.add(right_slot.slot_id)
        return conflicts, conflicting_slot_ids

    def load_slots(self, payload: dict[str, Any]) -> SlotLoadReport:
        raw_ref_time = payload.get("reference_time") or datetime.now(timezone.utc).isoformat()
        reference_dt = parse_iso_timestamp(raw_ref_time)
        district_zone = str(payload.get("district_zone") or "default_district").strip()
        raw_slots = payload.get("slots")
        if not isinstance(raw_slots, list):
            return SlotLoadReport(
                reference_time=reference_dt.isoformat(),
                district_zone=district_zone,
                total_received=0,
                status_code="INVALID_SLOTS_CONTAINER",
            )
        if not raw_slots:
            return SlotLoadReport(
                reference_time=reference_dt.isoformat(),
                district_zone=district_zone,
                total_received=0,
                status_code="EMPTY_SLOT_POOL",
            )
        parsed_candidates: list[tuple[int, WorkshopSessionSlot]] = []
        quarantined: list[QuarantinedSlotRecord] = []
        seen_slot_ids: set[str] = set()
        for raw_idx, raw_item in enumerate(raw_slots):
            parsed_slot, error_rec = self._parse_single_slot(raw_idx, raw_item, reference_dt)
            if error_rec is not None:
                quarantined.append(error_rec)
                continue
            if parsed_slot is None:
                continue
            if parsed_slot.slot_id in seen_slot_ids:
                quarantined.append(
                    QuarantinedSlotRecord(
                        raw_index=raw_idx,
                        slot_id=parsed_slot.slot_id,
                        reason_code="DUPLICATE_SLOT_ID",
                        detail=f"duplicate slot_id {parsed_slot.slot_id!r} in same batch",
                    )
                )
                continue
            seen_slot_ids.add(parsed_slot.slot_id)
            parsed_candidates.append((raw_idx, parsed_slot))
        overlaps, conflicting_ids = self.detect_schedule_overlaps([item for _, item in parsed_candidates])
        valid_slots: list[WorkshopSessionSlot] = []
        for raw_idx, candidate in parsed_candidates:
            if self._quarantine_overlapping and candidate.slot_id in conflicting_ids:
                quarantined.append(
                    QuarantinedSlotRecord(
                        raw_index=raw_idx,
                        slot_id=candidate.slot_id,
                        reason_code="SCHEDULE_VERSION_OVERLAP",
                        detail=(
                            f"workshop {candidate.workshop_id} session {candidate.session_code} "
                            f"version {candidate.schedule_version} overlaps another active version"
                        ),
                    )
                )
                continue
            valid_slots.append(candidate)
        if not valid_slots:
            status_code = "ALL_SLOTS_QUARANTINED"
        elif quarantined or overlaps:
            status_code = "PARTIAL_WITH_QUARANTINE"
        else:
            status_code = "OK"
        return SlotLoadReport(
            reference_time=reference_dt.isoformat(),
            district_zone=district_zone,
            total_received=len(raw_slots),
            valid_slots=tuple(valid_slots),
            quarantined_records=tuple(quarantined),
            overlap_conflicts=tuple(overlaps),
            status_code=status_code,
        )
