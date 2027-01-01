"""Hindi and English red-flag detector tests (deterministic, before any LLM)."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.i18n import LanguageCatalog
from app.pipeline import GroundedGuidancePipeline
from app.red_flags import detect_red_flag
from app.retrieval import Retriever

BACKEND_DIR = Path(__file__).resolve().parents[1]
LANGUAGES_DIR = BACKEND_DIR / "app" / "content" / "languages"


@pytest.mark.parametrize(
    ("text", "category"),
    [
        # English
        ("My child is choking and cannot speak", "breathing"),
        ("He stopped breathing just now", "breathing"),
        ("She is unconscious and not responding", "unconscious"),
        ("Crushing chest pain since ten minutes", "chest_pain"),
        ("There is heavy bleeding that will not stop", "bleeding"),
        ("He drank poison from a bottle", "poisoning_or_bite"),
        ("She is having a seizure right now", "seizure"),
        ("Heat stroke after working in the sun", "heat_stroke"),
        ("Deep burn on his arm", "severe_burn"),
        ("He is talking about suicide", "self_harm"),
        # Hindi
        ("बच्चा साँस नहीं ले रहा है", "breathing"),
        ("उसका दम घुट रहा है", "breathing"),
        ("वह बेहोश है और जवाब नहीं दे रहा", "unconscious"),
        ("उसके सीने में दर्द है", "chest_pain"),
        ("बहुत खून बह रहा है", "bleeding"),
        ("उसने जहर खा लिया", "poisoning_or_bite"),
        ("बच्चे को दौरा पड़ा है", "seizure"),
        ("उसे लू लग गई है", "heat_stroke"),
        ("साँप ने पैर में काटा है", "poisoning_or_bite"),
    ],
)
def test_red_flag_detected_in_english_and_hindi(text, category):
    match = detect_red_flag(text)
    assert match is not None, f"expected red flag for: {text}"
    assert match.category == category


@pytest.mark.parametrize(
    "text",
    [
        "I have a mild headache",
        "Small scratch on my knee",
        "मुझे हल्का सिरदर्द है",
        "मेरे हाथ पर छोटा कट है",
        "बच्चे को हल्की खांसी और जुकाम है",
    ],
)
def test_benign_text_does_not_trigger(text):
    assert detect_red_flag(text) is None


def test_hindi_priority_prefers_breathing_over_chest_pain():
    match = detect_red_flag("सीने में दर्द है और साँस लेने में तकलीफ है")
    assert match is not None
    assert match.category == "breathing"


@pytest.mark.parametrize("language", ["en", "hi"])
def test_red_flag_escalates_in_caller_language_without_llm_or_retrieval(language):
    import asyncio

    catalog = LanguageCatalog.load(LANGUAGES_DIR, "mr")
    pack = catalog.get_pack(language)

    class _ExplodingLLM:
        name = "exploding-llm"

        async def generate_json(self, **kwargs):  # pragma: no cover - must not run
            raise AssertionError("LLM must not be called for a red flag")

    class _ExplodingRetriever(Retriever):
        name = "exploding-retriever"

        def search(self, query, *, top_k=4, min_score=0.0):  # pragma: no cover
            raise AssertionError("Retrieval must not run for a red flag")

    pipeline = GroundedGuidancePipeline(
        catalog=catalog,
        retriever=_ExplodingRetriever(),
        llm=_ExplodingLLM(),
        top_k=4,
        min_score=0.2,
    )
    text = "my child is choking" if language == "en" else "बच्चे का दम घुट रहा है"
    result = asyncio.run(pipeline.answer(transcript=text, language=language))

    assert result.guidance_mode == "red_flag_escalation"
    assert result.emergency is True
    assert result.red_flag == "breathing"
    assert result.sources == ()
    assert result.condition is None
    assert result.answer_steps == (pack.phrase("red_flag_escalation"),)
    spoken = " ".join(result.answer_steps)
    assert "108" in spoken and "112" in spoken
    if language == "hi":
        assert any("\u0900" <= ch <= "\u097f" for ch in spoken)
