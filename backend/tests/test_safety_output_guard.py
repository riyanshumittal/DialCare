"""Safety guard tests: no medicine/dose output, and no answer below threshold."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from app.guidance import GroundingError, validate_answer
from app.i18n import LanguageCatalog
from app.llm import LLMClient
from app.pipeline import GroundedGuidancePipeline
from app.retrieval import RetrievedChunk, Retriever

BACKEND_DIR = Path(__file__).resolve().parents[1]
LANGUAGES_DIR = BACKEND_DIR / "app" / "content" / "languages"

EXCERPT = (
    "Cool a burn under clean running water for at least 20 minutes. "
    "Do not apply ice, butter, or toothpaste on a burn. "
    "Cover the burn loosely with a clean cloth."
)
GOOD_STEP = {
    "text": "Cool the burn under clean running water for 20 minutes.",
    "sources": ["S1"],
    "evidence": ["Cool a burn under clean running water for at least 20 minutes."],
}
GOOD_AVOID = {
    "text": "Do not apply ice, butter, or toothpaste on the burn.",
    "sources": ["S1"],
    "evidence": ["Do not apply ice, butter, or toothpaste on a burn."],
}
QUERY_PLAN = {"condition": "burns", "query": "burn first aid running water"}


def _chunk(score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="burns::chunk::0000",
        text=EXCERPT,
        score=score,
        source_id="burns",
        title="Burns first aid",
        publisher="Test Health Authority",
        url="https://health.example.gov.in/burns",
        published="2024",
        language="en",
        page=3,
    )


class ScriptedLLM(LLMClient):
    name = "scripted-llm"

    def __init__(self, responses) -> None:
        self._responses = list(responses)
        self.calls: list[str] = []

    async def generate(self, *, system: str, user: str, max_tokens: int = 900) -> str:
        self.calls.append(system)
        if not self._responses:
            raise AssertionError("LLM was called more times than expected")
        return self._responses.pop(0)


class FakeRetriever(Retriever):
    name = "fake-retriever"

    def __init__(self, chunks, *, ignore_min_score: bool = False) -> None:
        self._chunks = list(chunks)
        self._ignore_min_score = ignore_min_score
        self.calls: list[dict] = []

    def search(self, query: str, *, top_k: int = 4, min_score: float = 0.0):
        self.calls.append({"query": query, "top_k": top_k, "min_score": min_score})
        if self._ignore_min_score:
            return self._chunks[:top_k]
        return [chunk for chunk in self._chunks if chunk.score >= min_score][:top_k]


def _pipeline(llm: LLMClient, retriever: Retriever) -> GroundedGuidancePipeline:
    return GroundedGuidancePipeline(
        catalog=LanguageCatalog.load(LANGUAGES_DIR, "mr"),
        retriever=retriever,
        llm=llm,
        top_k=4,
        min_score=0.2,
    )


DOSE_DRAFTS = [
    "Give paracetamol 500 mg tablet for the pain.",
    "Give 2 tablets every 6 hours.",
    "Give syrup 5 ml three times a day.",
    "Apply an antibiotic ointment and take medicine for pain.",
]


@pytest.mark.parametrize("dose_text", DOSE_DRAFTS)
def test_medicine_or_dose_draft_is_replaced_by_safe_fallback(dose_text):
    draft = {
        "steps": [
            {"text": dose_text, "sources": ["S1"], "evidence": GOOD_STEP["evidence"]},
            GOOD_STEP,
        ],
        "avoid": [GOOD_AVOID],
    }
    llm = ScriptedLLM([json.dumps(QUERY_PLAN), json.dumps(draft)])
    retriever = FakeRetriever([_chunk(0.62)])
    result = asyncio.run(
        _pipeline(llm, retriever).answer(transcript="small burn on hand", language="en")
    )

    pack = LanguageCatalog.load(LANGUAGES_DIR, "mr").get_pack("en")
    assert result.guidance_mode == "grounding_fallback"
    assert result.fallback_reason.startswith("grounding_rejected:")
    assert result.answer_steps == (pack.phrase("grounding_fallback"),)
    assert result.sources == ()
    assert result.condition is None
    assert result.grounding_removed >= 1
    spoken = " ".join(result.answer_steps)
    assert "108" in spoken and "112" in spoken
    lowered = spoken.lower()
    for banned in ("paracetamol", "tablet", "syrup", "ml", "500", "ointment", "medicine"):
        assert banned not in lowered
    assert dose_text not in spoken


def test_grounding_check_itself_rejects_medicine_and_dose():
    excerpts = {"S1": _chunk(0.62)}
    for dose_text in DOSE_DRAFTS:
        with pytest.raises(GroundingError) as excinfo:
            validate_answer(
                {
                    "steps": [
                        {"text": dose_text, "sources": ["S1"], "evidence": GOOD_STEP["evidence"]},
                        GOOD_STEP,
                    ],
                    "avoid": [GOOD_AVOID],
                },
                excerpts=excerpts,
                language="en",
            )
        assert excinfo.value.code in {
            "answer_medicine_name",
            "answer_dose",
            "answer_number_not_in_source",
        }


@pytest.mark.parametrize("ignore_min_score", [False, True])
def test_below_threshold_retrieval_never_answers(ignore_min_score):
    llm = ScriptedLLM([json.dumps(QUERY_PLAN)])  # no draft reply available
    retriever = FakeRetriever([_chunk(0.05)], ignore_min_score=ignore_min_score)
    result = asyncio.run(
        _pipeline(llm, retriever).answer(transcript="small burn on hand", language="en")
    )

    pack = LanguageCatalog.load(LANGUAGES_DIR, "mr").get_pack("en")
    assert result.guidance_mode == "no_source_fallback"
    assert result.fallback_reason == "no_relevant_sources"
    assert result.answer_steps == (pack.phrase("no_source_fallback"),)
    assert result.condition is None
    assert result.sources == ()
    assert result.emergency is False
    # Only the extraction call happened; answer generation was never reached.
    assert len(llm.calls) == 1
    assert len(retriever.calls) == 1
    spoken = " ".join(result.answer_steps)
    assert "108" in spoken and "112" in spoken
    for leaked in ("running water", "toothpaste", "clean cloth"):
        assert leaked not in spoken.lower()
    if ignore_min_score:
        assert result.retrieval_score == pytest.approx(0.05)
