from __future__ import annotations

from typing import Any, Mapping, Sequence
from numbers import Real
import json
import math
import statistics
from pathlib import Path

from .schema import AGENT_MECHANISMS, MCR_AGENT_NAMES, MECHANISM_NAMES
from .correction import apply_signed_reliability
from .reliability import conditional_reliability, normalize_mechanism_scores


ABSTAIN_REASONS = (
    "degenerate_input",
    "missing_context",
    "insufficient_evidence",
    "mechanism_absent",
)


ABSTAIN_MODES = ("compat", "strict")


def resolve_abstention(
    strength: float,
    confidence: float,
    payload: Mapping[str, Any],
    *,
    mode: str = "compat",
) -> tuple[bool, str | None, bool]:
    """Resolve the explicit abstention flag for one agent slot.

    Returns ``(abstain, abstain_reason, abstain_inferred)``.

    Contract (MCR-RASE v1, Gate-1):

    * ``abstain == true``  requires ``strength == 0.0``, ``confidence == 0.0``
      and ``abstain_reason`` in :data:`ABSTAIN_REASONS`.
    * ``abstain == false`` requires ``abstain_reason is None`` and
      ``confidence > 0``. The strict positivity of the confidence is what keeps
      the legacy fusion weight ``W = R * C`` non-zero for every judged slot, so
      that ``abstain`` becomes the only path to a zero-weight contribution.
    * When the field is absent, ``compat`` infers it from the legacy encoding
      ``strength == 0 and confidence == 0`` and reports ``abstain_inferred=True``.
      An inferred abstention carries ``abstain_reason = None``: the legacy
      artifact never recorded a reason and inventing one would fabricate data.
    * When the field is absent, ``strict`` rejects the response.
    """

    if mode not in ABSTAIN_MODES:
        raise ValueError("abstain_mode must be one of " + ", ".join(ABSTAIN_MODES))

    if "abstain" in payload:
        flag = payload["abstain"]
        if not isinstance(flag, bool):
            raise ValueError("abstain must be a boolean")
        reason = payload.get("abstain_reason")
        inferred_flag = payload.get("abstain_inferred") is True
        if flag:
            if strength != 0.0 or confidence != 0.0:
                raise ValueError(
                    "abstain=true requires strength == 0.0 and confidence == 0.0"
                )
            if inferred_flag:
                # A flag the reader inferred from the legacy encoding cannot carry
                # a model-declared reason, so the reason requirement is waived --
                # but a fabricated reason is still rejected.
                if reason is not None:
                    raise ValueError(
                        "an inferred abstention must not carry an abstain_reason"
                    )
                return True, None, True
            if reason not in ABSTAIN_REASONS:
                raise ValueError(
                    "abstain_reason must be one of " + ", ".join(ABSTAIN_REASONS)
                )
            return True, str(reason), False
        if reason is not None:
            raise ValueError("abstain_reason must be null when abstain=false")
        if confidence <= 0.0:
            raise ValueError("abstain=false requires confidence > 0")
        return False, None, inferred_flag

    if mode == "strict":
        raise ValueError("abstain is required in strict mode")

    inferred = strength == 0.0 and confidence == 0.0
    return inferred, None, True


DEFAULT_MCR_ROUTING = "mechanism"


class PanelController:
    """Model-free view of frozen MCR-RASE routing and strength fusion."""

    MECHANISM_COVERAGE_TOP_K = 2
    ROUTING_POLICY = "mechanism_coverage_first_v2"
    PHASE0_ROUTING_POLICY = "phase0_fixed_panel_ablation"

    def __init__(self, *, offsets=None, abstain_mode="compat", phase0_only=False):
        if abstain_mode not in ABSTAIN_MODES:
            raise ValueError(f"Invalid abstention mode: {abstain_mode}")
        self.agent_list = MCR_AGENT_NAMES
        self.n_initial = 3
        self.vote_threshold = 0.5
        self.bias_shifts = offsets
        self.abstain_mode = abstain_mode
        self.routing_ablation = "phase0" if phase0_only else DEFAULT_MCR_ROUTING

    def route(self, mechanism_scores, global_profile, mechanism_profile):
        """Route from an already recorded mechanism vector and frozen profile."""
        weights, backoff = normalize_mechanism_scores(mechanism_scores)
        reliability = {name: conditional_reliability(
            global_profile[name], mechanism_profile[name], weights
        )[0] for name in MCR_AGENT_NAMES}
        panel, diagnostics = self._route(reliability, weights, use_global_backoff=backoff)
        return panel, reliability, diagnostics

    def fuse(self, panel, reliability, recorded_outputs):
        """Use the selected panel with its original ordered, recorded outputs."""
        outputs = {name: recorded_outputs[name] for name in panel if name in recorded_outputs}
        return self._aggregate(outputs, reliability)


    @staticmethod
    def _unit(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, Real):
            return None
        number = float(value)
        if not math.isfinite(number) or not 0.0 <= number <= 1.0:
            return None
        return number


    def _select(self, conditional: Mapping[str, float]) -> list[str]:
        order = {name: index for index, name in enumerate(self.agent_list)}
        ranked = sorted(
            self.agent_list,
            key=lambda name: (-float(conditional[name]), order[name]),
        )
        return ranked[: self.n_initial]


    def _route(
        self,
        conditional: Mapping[str, float],
        mechanism_weights: Mapping[str, float],
        *,
        use_global_backoff: bool = False,
    ) -> tuple[list[str], dict[str, Any]]:
        """Select the panel by mechanism coverage first, reliability as tie-break.

        Scheme B of the v2 routing design. ``_select`` remains the untouched
        Phase-0 baseline and is reused verbatim both as the fallback panel and as
        the fill order, so the baseline path stays auditable and byte-comparable.
        Only text-derived mechanism weights and the frozen profile's reliabilities
        are consumed: no ground truth is read, no profile is mutated, and the
        panel never grows beyond ``n_initial``.
        """

        phase0_panel = self._select(conditional)

        if self.routing_ablation != DEFAULT_MCR_ROUTING:
            # Routing-ablation control: force the Phase-0 fixed panel and disable
            # mechanism-aware routing. Nothing else about the method changes --
            # the mechanism estimate is still computed and recorded, and the
            # conditional reliability still enters the fusion weights -- so this
            # isolates routing and only routing.
            return list(phase0_panel), {
                "routing_policy": self.PHASE0_ROUTING_POLICY,
                "routing_ablation": self.routing_ablation,
                "mechanism_top_k": [],
                "mechanism_owner_selected": {name: False for name in self.agent_list},
                "mechanism_coverage": 0.0,
                "panel_changed_vs_phase0": False,
                "panel_set_changed_vs_phase0": False,
                "phase0_panel": list(phase0_panel),
                "used_mechanism_backoff": bool(use_global_backoff),
            }

        # A fully zeroed mechanism vector means "no mechanism evidence at all":
        # defer entirely to the Phase-0 panel instead of inventing coverage.
        if use_global_backoff:
            mechanism_top_k: list[str] = []
        else:
            mechanism_top_k = sorted(
                MECHANISM_NAMES,
                key=lambda mechanism: (
                    -float(mechanism_weights.get(mechanism, 0.0)),
                    MECHANISM_NAMES.index(mechanism),
                ),
            )[: self.MECHANISM_COVERAGE_TOP_K]

        selected: list[str] = []
        # 1) Coverage first: owners of the top-K mechanisms, in agent_list order.
        for name in self.agent_list:
            if AGENT_MECHANISMS.get(name) in mechanism_top_k and name not in selected:
                selected.append(name)
        # 2) Reliability tie-break / fill, consuming the Phase-0 ranking order.
        for name in phase0_panel:
            if len(selected) >= self.n_initial:
                break
            if name not in selected:
                selected.append(name)
        # Defensive tail: unreachable while n_initial <= len(agent_list), but it
        # keeps the panel-size contract explicit rather than implicit.
        for name in self.agent_list:
            if len(selected) >= self.n_initial:
                break
            if name not in selected:
                selected.append(name)
        selected = selected[: self.n_initial]

        covered = [
            mechanism
            for mechanism in mechanism_top_k
            if any(AGENT_MECHANISMS.get(name) == mechanism for name in selected)
        ]
        routing: dict[str, Any] = {
            "routing_policy": self.ROUTING_POLICY,
            "mechanism_top_k": list(mechanism_top_k),
            "mechanism_owner_selected": {
                name: bool(
                    AGENT_MECHANISMS.get(name) in mechanism_top_k and name in selected
                )
                for name in self.agent_list
            },
            "mechanism_coverage": (
                len(covered) / len(mechanism_top_k) if mechanism_top_k else 0.0
            ),
            "panel_changed_vs_phase0": selected != phase0_panel,
            # Order-insensitive companion: distinguishes a genuine expert
            # replacement from a mere reordering of the same panel.
            "panel_set_changed_vs_phase0": set(selected) != set(phase0_panel),
            "phase0_panel": list(phase0_panel),
            "used_mechanism_backoff": bool(use_global_backoff),
        }
        return selected, routing


    def _aggregate(
        self,
        outputs: Mapping[str, Mapping[str, Any]],
        reliability: Mapping[str, float],
    ) -> tuple[dict[str, Any], dict[str, float], bool, dict[str, Any]]:
        """Fuse the panel, partitioning it explicitly before any weighting.

        The fusion mathematics is unchanged: a judged slot still contributes
        ``W = R * C``, and an abstaining slot still contributes nothing to either
        the numerator or the denominator. What changes is that the partition is
        now explicit instead of emerging from ``C == 0``, so abstentions no longer
        leak into the vote counters.

        Returned panel statistics are reported separately from the vote payload so
        that they cannot leak into the top-level prediction record.
        """

        # SRC is applied to a copy so `all_agent_outputs` keeps raw strengths.
        outputs = apply_signed_reliability(outputs, self.bias_shifts)

        live: dict[str, tuple[float, float]] = {}
        abstained: dict[str, tuple[float, float]] = {}
        abstain_reasons: dict[str, str | None] = {}
        invalid: list[str] = []

        for name, output in outputs.items():
            if output.get("status") != "valid":
                invalid.append(name)
                continue
            strength = self._unit(output.get("strength"))
            confidence = self._unit(output.get("confidence"))
            if strength is None or confidence is None:
                invalid.append(name)
                continue
            try:
                is_abstain, reason, _inferred = resolve_abstention(
                    strength,
                    confidence,
                    output,
                    mode=self.abstain_mode,
                )
            except ValueError:
                # A slot that violates the abstention contract is not usable
                # evidence. Fail closed rather than silently guessing.
                invalid.append(name)
                continue
            if is_abstain:
                abstained[name] = (strength, confidence)
                abstain_reasons[name] = reason
            else:
                live[name] = (strength, confidence)

        panel_stats = {
            "n_abstain": len(abstained),
            "n_invalid": len(invalid),
            "abstained_agents": list(abstained),
            "abstain_reasons": abstain_reasons,
            "effective_panel_size": len(live),
            "used_abstention_fallback": False,
        }

        if not live and not abstained:
            return {
                "status": "invalid",
                "prediction": None,
                "predicted_label": None,
                "confidence": None,
                "prediction_confidence": None,
                "sarcastic_votes": 0,
                "literal_votes": 0,
                "reasoning": "No valid agent outputs",
            }, {}, True, panel_stats

        if not live:
            # P1: every valid slot abstained. Preserve the frozen behaviour
            # exactly -- the unweighted mean over the abstaining slots, whose
            # strength is 0.0 by contract -- and flag it explicitly instead of
            # emitting status="invalid".
            final_probability = (
                sum(value[0] for value in abstained.values()) / len(abstained)
            )
            panel_stats["used_abstention_fallback"] = True
            predicted_label = int(final_probability >= self.vote_threshold)
            return {
                "status": "valid",
                "prediction": "sarcastic" if predicted_label else "not_sarcastic",
                "predicted_label": predicted_label,
                "confidence": final_probability,
                "prediction_confidence": (
                    final_probability if predicted_label else 1.0 - final_probability
                ),
                "sarcastic_votes": 0,
                "literal_votes": 0,
                "reasoning": (
                    f"MCR all-agent abstention fallback {final_probability:.4f} against "
                    f"threshold {self.vote_threshold:.4f}; abstained={len(abstained)}"
                ),
            }, {}, True, panel_stats

        fusion_weights = {
            name: max(0.0, float(reliability[name])) * confidence
            for name, (_, confidence) in live.items()
        }
        weight_sum = sum(fusion_weights.values())
        used_fusion_fallback = weight_sum <= 0.0
        if used_fusion_fallback:
            final_probability = sum(value[0] for value in live.values()) / len(live)
        else:
            final_probability = sum(
                fusion_weights[name] * live[name][0]
                for name in live
            ) / weight_sum
        predicted_label = int(final_probability >= self.vote_threshold)
        votes = [int(strength >= self.vote_threshold) for strength, _ in live.values()]
        sarcastic_votes = sum(votes)
        return {
            "status": "valid",
            "prediction": "sarcastic" if predicted_label else "not_sarcastic",
            "predicted_label": predicted_label,
            "confidence": final_probability,
            "prediction_confidence": (
                final_probability if predicted_label else 1.0 - final_probability
            ),
            "sarcastic_votes": sarcastic_votes,
            "literal_votes": len(votes) - sarcastic_votes,
            "reasoning": (
                f"MCR confidence-weighted fusion {final_probability:.4f} against "
                f"threshold {self.vote_threshold:.4f}; fallback={used_fusion_fallback}"
            ),
        }, fusion_weights, used_fusion_fallback, panel_stats
