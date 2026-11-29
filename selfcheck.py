"""Exercise the extracted mechanisms with synthetic scores."""

from mcr_rase import PanelController, budgeted_shifts
from mcr_rase.schema import MCR_AGENT_NAMES, MECHANISM_NAMES


def main():
    global_profile = dict(zip(MCR_AGENT_NAMES, (.80, .82, .91, .83, .89, .80), strict=True))
    profile = {a: dict.fromkeys(MECHANISM_NAMES, val) for a, val in global_profile.items()}
    relevance = dict(zip(MECHANISM_NAMES, (.99, .81, .29, .27, .38, .20), strict=True))
    panel, reliability, details = PanelController().route(relevance, global_profile, profile)
    assert details["mechanism_top_k"] == list(MECHANISM_NAMES[:2])
    assert panel == list(MCR_AGENT_NAMES[:3])
    fallback, _, _ = PanelController().route(dict.fromkeys(MECHANISM_NAMES, 0), global_profile, profile)
    assert fallback == [MCR_AGENT_NAMES[i] for i in (2, 4, 3)]

    outputs = {name: {"status": "valid", "strength": .4, "confidence": .7, "abstain": False} for name in panel}
    outputs[panel[0]].update(confidence=0.0, strength=0.0, abstain=True, abstain_reason="insufficient_evidence")
    offsets = dict.fromkeys(MCR_AGENT_NAMES, .125)
    inactive, _, _, g = budgeted_shifts(offsets, [.45], [.55])
    assert g == 1 and inactive == offsets
    active, _, _, g = budgeted_shifts(offsets, [.2], [.6])
    assert .49 < g < .51 and active[panel[0]] < inactive[panel[0]]
    src = PanelController(offsets=offsets).fuse(panel, reliability, outputs)
    inactive_bsrc = PanelController(offsets=inactive).fuse(panel, reliability, outputs)
    assert src == inactive_bsrc and src[0]["predicted_label"] == 1
    assert src[3]["n_abstain"] == 1 and outputs[panel[1]]["strength"] == .4
    print("Coverage-first routing, zero-evidence backoff, fixed threshold, abstention and exact gate identity passed.")


if __name__ == "__main__":
    main()
