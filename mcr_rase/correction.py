from __future__ import annotations

from typing import Any, Mapping, Sequence
from numbers import Real
import json
import math
import statistics
from pathlib import Path

from .schema import MCR_AGENT_NAMES


DEFAULT_BASE_RATE = 0.5


_MAX_ABS_SHIFT = 0.75


def apply_signed_reliability(
    outputs: Mapping[str, Mapping[str, Any]],
    bias_shifts: Mapping[str, float] | None,
) -> Mapping[str, Mapping[str, Any]]:
    """Return a copy of ``outputs`` with each expert's strength shifted by ``b_i``.

    ``None`` (or an empty mapping) returns the *same object*, so a run that does
    not request SRC is bit-for-bit the v1 path.

    The returned mapping is meant for the vote only: callers keep the original
    ``outputs`` for ``all_agent_outputs`` so the raw strengths stay on record.

    A slot that declares ``abstain: true`` is passed through untouched.  Its
    ``strength`` is the contract token ``0.0`` rather than a judgement, and the
    Gate-1 abstention contract rejects any other value there, so shifting it
    would convert a declared abstention into an unusable slot.
    """

    if not bias_shifts:
        return outputs
    shifted: dict[str, Mapping[str, Any]] = {}
    for name, output in outputs.items():
        shift = float(bias_shifts.get(str(name), 0.0))
        if shift == 0.0 or not isinstance(output, Mapping):
            shifted[name] = output
            continue
        if output.get("abstain") is True:
            # An abstaining slot's ``strength == 0.0`` is a contract token, not a
            # judgement: the Gate-1 abstention contract requires exactly 0.0
            # there, so shifting it would turn a declared abstention into a
            # contract violation and silently reclassify the slot as unusable.
            # Abstentions carry no evidence, hence nothing to calibrate.
            shifted[name] = output
            continue
        strength = output.get("strength")
        if (
            isinstance(strength, bool)
            or not isinstance(strength, (int, float))
            or not math.isfinite(float(strength))
        ):
            # An invalid or missing strength is not a number SRC may move; the
            # downstream fusion already treats it as unusable.
            shifted[name] = output
            continue
        adjusted = dict(output)
        adjusted["strength"] = min(1.0, max(0.0, float(strength) + shift))
        shifted[name] = adjusted
    return shifted


def _observed_strengths(records: Sequence[Mapping[str, Any]]) -> dict[str, list[float]]:
    observed: dict[str, list[float]] = {}
    for record in records:
        outputs = record.get("all_agent_outputs")
        if not isinstance(outputs, Mapping):
            continue
        for name, output in outputs.items():
            if not isinstance(output, Mapping):
                continue
            if str(output.get("status", "valid")).lower() != "valid":
                continue
            if output.get("abstain") is True:
                continue
            strength = output.get("strength")
            if (
                isinstance(strength, bool)
                or not isinstance(strength, (int, float))
                or not math.isfinite(float(strength))
            ):
                continue
            observed.setdefault(str(name), []).append(float(strength))
    return observed


def fit_bias_shifts(
    prediction_path: str | Path,
    *,
    base_rate: float = DEFAULT_BASE_RATE,
) -> dict[str, float]:
    """Fit one shift per expert so each expert's median strength lands on the base rate.

    Uses only the marginal distribution of ``strength``: the ground-truth labels
    in the calibration file are never read.
    """

    if not 0.0 < float(base_rate) < 1.0:
        raise ValueError("base_rate must be strictly between 0 and 1")
    path = Path(prediction_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Calibration predictions not found: {path}")

    records: list[Mapping[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(record, Mapping):
                raise ValueError(f"Record at {path}:{line_number} must be a JSON object")
            records.append(record)
    if not records:
        raise ValueError(f"{path} contains no records")

    observed = _observed_strengths(records)
    if not observed:
        raise ValueError(f"{path} contains no usable agent strengths")

    shifts: dict[str, float] = {}
    for name in sorted(observed):
        values = observed[name]
        shift = float(base_rate) - statistics.median(values)
        shifts[name] = round(min(_MAX_ABS_SHIFT, max(-_MAX_ABS_SHIFT, shift)), 10)
    return shifts


def split_bias(b: Mapping[str, float]) -> dict[str, Any]:
    """m, u, d for the six-expert bias vector."""
    vals = [float(b[a]) for a in MCR_AGENT_NAMES]
    m = statistics.fmean(vals)
    u = {a: m for a in MCR_AGENT_NAMES}
    d = {a: float(b[a]) - m for a in MCR_AGENT_NAMES}
    return {"m": m, "u": u, "d": d}


def v2_bias(b: Mapping[str, float], g: float) -> dict[str, float]:
    """b_i^v2 = d_i + g * u_i, equivalently (b_i - m) + g*m."""
    s = split_bias(b)
    return {a: s["d"][a] + g * s["u"][a] for a in MCR_AGENT_NAMES}


def budgeted_shifts(offsets, native_calibration, src_calibration, budget=0.20):
    """Return the ordered B-SRC shifts and the paired calibration statistics.

    Both vectors must come from the same inputs and frozen aggregation path.
    """
    if not math.isfinite(budget) or budget < 0.0:
        raise ValueError("The budget must be non-negative and finite")
    if len(native_calibration) != len(src_calibration) or len(src_calibration) == 0:
        raise ValueError("Provide nonempty aligned calibration vectors")
    if set(offsets) != set(MCR_AGENT_NAMES):
        raise ValueError("B-SRC requires a complete six-expert vector")
    delta = statistics.fmean(s-n for n,s in zip(native_calibration, src_calibration, strict=True))
    q = abs(delta)
    g = min(1.0, budget / (q + 1e-12))
    if g == 1.0:
        return dict(offsets), delta, q, g
    return v2_bias(offsets, g), delta, q, g
