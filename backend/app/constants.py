"""Small shared constants for the call flow and guidance modes."""

PHASE = "phase-4"


class CallState:
    LANGUAGE_SELECTION = "language_selection"
    LISTENING = "listening"
    ANSWERED = "answered"
    ENDED = "ended"


ALLOWED_KEYS = frozenset("0123456789*#")
EMERGENCY_NUMBERS = ("108", "112")

# Guidance modes recorded on calls, turns, and pipeline results.
GUIDANCE_MODE_NONE = "no_guidance_yet"
GUIDANCE_MODE_RED_FLAG = "red_flag_escalation"
GUIDANCE_MODE_GROUNDED = "grounded_answer"
GUIDANCE_MODE_NO_SOURCE = "no_source_fallback"
GUIDANCE_MODE_LLM_FALLBACK = "llm_fallback"
GUIDANCE_MODE_GROUNDING_FALLBACK = "grounding_fallback"
GUIDANCE_MODE_STT_RETRY = "stt_retry"
GUIDANCE_MODE_SERVICE_FALLBACK = "service_fallback"
# Rows written by the old placeholder remain readable in the dashboard log.
GUIDANCE_MODE_LEGACY_PLACEHOLDER = "phase1_placeholder"
