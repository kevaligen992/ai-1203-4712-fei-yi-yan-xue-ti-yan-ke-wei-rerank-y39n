from __future__ import annotations

from decimal import Decimal, localcontext
import math
from typing import Sequence

from craft_workshop_rerank.session_slot_loader.contracts import WorkshopSessionSlot

from .contracts import SlotUrgencyScore, UrgencyBatchReport, UrgencyModelConfig


def _validate_logits(logits: Sequence[float]) -> list[float]:
    validated: list[float] = []
    for position, value in enumerate(logits):
        numeric = float(value)
        if math.isnan(numeric) or math.isinf(numeric):
            raise ValueError(f"logit at index {position} must be finite, got {value!r}")
        validated.append(numeric)
    return validated


def stable_logsumexp(logits: Sequence[float]) -> float:
    if not logits:
        return float("-inf")
    clean_logits = _validate_logits(logits)
    peak_logit = max(clean_logits)
    shifted_sum = 0.0
    for logit in clean_logits:
        delta = logit - peak_logit
        if delta < -745.0:
            continue
        shifted_sum += math.exp(delta)
    if shifted_sum <= 0.0:
        return peak_logit
    return peak_logit + math.log(shifted_sum)


def stable_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
    if not logits:
        return []
    if temperature <= 0.0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    clean_logits = _validate_logits(logits)
    scaled = [logit / temperature for logit in clean_logits]
    lse = stable_logsumexp(scaled)
    weights: list[float] = []
    for scaled_val in scaled:
        log_prob = scaled_val - lse
        if log_prob < -745.0:
            weights.append(0.0)
        else:
            weights.append(math.exp(log_prob))
    total_weight = sum(weights)
    if total_weight <= 0.0 or not math.isfinite(total_weight):
        uniform = 1.0 / float(len(weights))
        return [uniform for _ in weights]
    return [weight / total_weight for weight in weights]


def high_precision_logsumexp(logits: Sequence[float], precision: int = 80) -> Decimal:
    if not logits:
        return Decimal("-Infinity")
    clean_logits = _validate_logits(logits)
    with localcontext() as ctx:
        ctx.prec = precision
        dec_values = [Decimal(str(val)) for val in clean_logits]
        peak = max(dec_values)
        acc = Decimal("0")
        for dec_val in dec_values:
            acc += (dec_val - peak).exp()
        return peak + acc.ln()


def high_precision_softmax(
    logits: Sequence[float],
    temperature: float = 1.0,
    precision: int = 80,
) -> list[float]:
    if not logits:
        return []
    clean_logits = _validate_logits(logits)
    with localcontext() as ctx:
        ctx.prec = precision
        temp_dec = Decimal(str(temperature))
        scaled = [Decimal(str(val)) / temp_dec for val in clean_logits]
        peak = max(scaled)
        exps = [(val - peak).exp() for val in scaled]
        denom = sum(exps, Decimal("0"))
        return [float(exp_val / denom) for exp_val in exps]


class CountdownUrgencyService:
    def __init__(self, config: UrgencyModelConfig | None = None) -> None:
        self._config = config or UrgencyModelConfig()
        if self._config.half_life_minutes <= 0.0:
            raise ValueError("half_life_minutes must be positive")
        if self._config.temperature <= 0.0:
            raise ValueError("temperature must be positive")

    @property
    def config(self) -> UrgencyModelConfig:
        return self._config

    def classify_urgency_band(
        self,
        minutes_to_start: float,
        remaining_seats: int,
    ) -> str:
        if remaining_seats <= 0:
            return "SOLD_OUT"
        if minutes_to_start <= 0.0:
            return "STARTED_OR_EXPIRED"
        if minutes_to_start <= self._config.imminent_window_minutes:
            return "IMMINENT"
        if minutes_to_start <= self._config.half_life_minutes:
            return "SOON"
        if minutes_to_start <= 720.0:
            return "SAME_DAY"
        return "NEXT_DAY"

    def compute_raw_urgency_logit(
        self,
        minutes_to_start: float,
        remaining_ratio: float,
        remaining_seats: int,
        extra_logit_override: float = 0.0,
    ) -> float:
        if remaining_seats <= 0:
            return self._config.sold_out_penalty_logit + extra_logit_override
        clamped_minutes = max(minutes_to_start, 0.0)
        decay_rate = math.log(2.0) / self._config.half_life_minutes
        time_component = 3.2 * math.exp(-decay_rate * clamped_minutes)
        clamped_ratio = min(max(remaining_ratio, 0.0), 1.0)
        scarcity_component = self._config.scarcity_boost * (1.0 - clamped_ratio)
        imminent_bonus = (
            self._config.imminent_bonus_logit
            if 0.0 < minutes_to_start <= self._config.imminent_window_minutes
            else 0.0
        )
        expired_penalty = -12.0 if minutes_to_start < 0.0 else 0.0
        return time_component + scarcity_component + imminent_bonus + expired_penalty + extra_logit_override

    def score_custom_logits(
        self,
        slot_ids: Sequence[str],
        raw_logits: Sequence[float],
        minutes_list: Sequence[float] | None = None,
        remaining_ratios: Sequence[float] | None = None,
    ) -> UrgencyBatchReport:
        if len(slot_ids) != len(raw_logits):
            raise ValueError("slot_ids and raw_logits must have equal length")
        if not slot_ids:
            return UrgencyBatchReport(
                slot_scores=tuple(),
                logsumexp_value=float("-inf"),
                max_logit=0.0,
                min_logit=0.0,
                softmax_sum=0.0,
                status_code="EMPTY_CANDIDATES",
            )
        clean_logits = _validate_logits(raw_logits)
        scaled_logits = [logit / self._config.temperature for logit in clean_logits]
        lse_val = stable_logsumexp(scaled_logits)
        softmax_weights = stable_softmax(clean_logits, temperature=self._config.temperature)
        peak_weight = max(softmax_weights)
        results: list[SlotUrgencyScore] = []
        for idx, slot_id in enumerate(slot_ids):
            mins = float(minutes_list[idx]) if minutes_list is not None else 60.0
            ratio = float(remaining_ratios[idx]) if remaining_ratios is not None else 0.5
            weight = softmax_weights[idx]
            norm_score = weight / peak_weight if peak_weight > 0.0 else 0.0
            band = self.classify_urgency_band(mins, 1 if ratio > 0.0 else 0)
            results.append(
                SlotUrgencyScore(
                    slot_id=slot_id,
                    minutes_to_start=mins,
                    remaining_ratio=ratio,
                    raw_urgency_logit=clean_logits[idx],
                    scaled_logit=scaled_logits[idx],
                    softmax_weight=weight,
                    normalized_urgency=norm_score,
                    urgency_band=band,
                )
            )
        return UrgencyBatchReport(
            slot_scores=tuple(results),
            logsumexp_value=lse_val,
            max_logit=max(scaled_logits),
            min_logit=min(scaled_logits),
            softmax_sum=sum(softmax_weights),
            status_code="OK",
        )

    def score_slots(
        self,
        slots: Sequence[WorkshopSessionSlot],
        extra_logit_overrides: dict[str, float] | None = None,
    ) -> UrgencyBatchReport:
        if not slots:
            return UrgencyBatchReport(
                slot_scores=tuple(),
                logsumexp_value=float("-inf"),
                max_logit=0.0,
                min_logit=0.0,
                softmax_sum=0.0,
                status_code="EMPTY_CANDIDATES",
            )
        overrides = extra_logit_overrides or {}
        raw_logits: list[float] = []
        slot_ids: list[str] = []
        minutes_list: list[float] = []
        ratio_list: list[float] = []
        for slot in slots:
            slot_ids.append(slot.slot_id)
            minutes_list.append(slot.minutes_to_start)
            ratio_list.append(slot.remaining_ratio)
            raw_logits.append(
                self.compute_raw_urgency_logit(
                    minutes_to_start=slot.minutes_to_start,
                    remaining_ratio=slot.remaining_ratio,
                    remaining_seats=slot.remaining_seats,
                    extra_logit_override=float(overrides.get(slot.slot_id, 0.0)),
                )
            )
        return self.score_custom_logits(
            slot_ids=slot_ids,
            raw_logits=raw_logits,
            minutes_list=minutes_list,
            remaining_ratios=ratio_list,
        )
