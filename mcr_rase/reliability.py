from __future__ import annotations

from typing import Any, Mapping, Sequence
from numbers import Real
import json
import math
import statistics
from pathlib import Path

from .schema import MECHANISM_NAMES


def validate_mechanism_scores(scores: Mapping[str, Any]) -> dict[str, float]:
    """Strictly validate a complete six-mechanism score vector."""

    if not isinstance(scores, Mapping) or set(scores) != set(MECHANISM_NAMES):
        raise ValueError("mechanism scores must contain the complete taxonomy")
    validated: dict[str, float] = {}
    for name in MECHANISM_NAMES:
        value = scores[name]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"mechanism score {name} must be between 0 and 1")
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            raise ValueError(f"mechanism score {name} must be between 0 and 1")
        validated[name] = number
    return validated


def normalize_mechanism_scores(
    scores: Mapping[str, Any],
    *,
    epsilon: float = 1e-12,
) -> tuple[dict[str, float], bool]:
    """Return L1 weights and whether global-reliability backoff is required.

    Mechanism relevance values are independent soft scores, not a type posterior.
    Missing or invalid values contribute zero. When all scores are zero, the
    caller must use global reliability rather than inventing uniform evidence.
    """

    if not isinstance(scores, Mapping):
        raise ValueError("mechanism scores must be an object")
    bounded: dict[str, float] = {}
    for name in MECHANISM_NAMES:
        value = scores.get(name, 0.0)
        if isinstance(value, bool) or not isinstance(value, Real):
            bounded[name] = 0.0
            continue
        number = float(value)
        bounded[name] = number if math.isfinite(number) and 0.0 <= number <= 1.0 else 0.0
    total = sum(bounded.values())
    if total <= epsilon:
        return {name: 0.0 for name in MECHANISM_NAMES}, True
    return {name: bounded[name] / total for name in MECHANISM_NAMES}, False


def _unit(value: Any, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a number between 0 and 1")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{field} must be a number between 0 and 1")
    return number


def shrinkage_weight(effective_mass: float, tau: float) -> float:
    """Return ``lambda = n_eff / (n_eff + tau)`` for empirical shrinkage."""

    if isinstance(effective_mass, bool) or not isinstance(effective_mass, Real):
        raise ValueError("effective_mass must be a non-negative finite number")
    if isinstance(tau, bool) or not isinstance(tau, Real):
        raise ValueError("tau must be a positive finite number")
    mass = float(effective_mass)
    prior_strength = float(tau)
    if not math.isfinite(mass) or mass < 0.0:
        raise ValueError("effective_mass must be a non-negative finite number")
    if not math.isfinite(prior_strength) or prior_strength <= 0.0:
        raise ValueError("tau must be a positive finite number")
    return mass / (mass + prior_strength)


def shrink_reliability(
    raw_reliability: float,
    global_reliability: float,
    *,
    effective_mass: float,
    tau: float,
) -> tuple[float, float]:
    """Shrink a sparse mechanism estimate toward frozen global reliability."""

    raw = _unit(raw_reliability, field="raw_reliability")
    global_score = _unit(global_reliability, field="global_reliability")
    weight = shrinkage_weight(effective_mass, tau)
    score = weight * raw + (1.0 - weight) * global_score
    return min(1.0, max(0.0, score)), weight


def conditional_reliability(
    global_reliability: float,
    mechanism_reliability: Mapping[str, Any],
    mechanism_weights: Mapping[str, Any],
    *,
    epsilon: float = 1e-12,
) -> tuple[float, bool]:
    """Compute ``sum_k w_k(x) R(agent,k)`` or use global backoff.

    This is a soft evidence mixture, not a sarcasm-type posterior. The function
    accepts no labels and has no update path.
    """

    global_score = _unit(global_reliability, field="global_reliability")
    if not isinstance(mechanism_reliability, Mapping):
        raise ValueError("mechanism_reliability must be an object")
    if set(mechanism_reliability) != set(MECHANISM_NAMES):
        raise ValueError("mechanism_reliability must contain the complete taxonomy")
    if not isinstance(mechanism_weights, Mapping):
        raise ValueError("mechanism_weights must be an object")

    reliabilities = {
        name: _unit(
            mechanism_reliability[name],
            field=f"mechanism_reliability.{name}",
        )
        for name in MECHANISM_NAMES
    }
    weights: dict[str, float] = {}
    for name in MECHANISM_NAMES:
        value = mechanism_weights.get(name, 0.0)
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"mechanism_weights.{name} must be non-negative")
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(f"mechanism_weights.{name} must be non-negative")
        weights[name] = number

    total = sum(weights.values())
    if total <= epsilon:
        return global_score, True
    score = sum(weights[name] * reliabilities[name] for name in MECHANISM_NAMES) / total
    return min(1.0, max(0.0, score)), False
