MECHANISM_NAMES = (
    "semantic_incongruity",
    "pragmatic_contrast",
    "rhetorical_device",
    "emotion_polarity_inversion",
    "commonsense_violation",
    "persona_conflict",
)


MCR_AGENT_NAMES = (
    "SemanticIncongruityAgent",
    "PragmaticContrastAgent",
    "RhetoricalDeviceAgent",
    "EmotionPolarityInverterAgent",
    "CommonSenseViolationAgent",
    "PersonaConflictAgent",
)


AGENT_MECHANISMS = dict(zip(MCR_AGENT_NAMES, MECHANISM_NAMES))
