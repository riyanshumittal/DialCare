"""Grounded first-aid guidance pipeline.

The order is fixed and safety-first:

1. **Red-flag check** - deterministic plain-Python detection before any LLM
   call or retrieval. A match escalates immediately to 108 / 112 with a fixed
   localized message (``red_flag_escalation``).
2. **Query + condition extraction** - the LLM receives the caller transcript
   only as untrusted JSON data and returns an English retrieval query plus a
   short condition label (``llm_fallback`` on failure).
3. **Retrieval** - ChromaDB over official sources only, filtered by the
   configured similarity threshold. No hits at or above the threshold, an
   unavailable index, or an empty query all lead to ``no_source_fallback``.
4. **Grounded answer generation** - the LLM sees only the retrieved excerpts
   (plus the transcript as untrusted data) and must return 2-3 steps and an
   optional 0-3 item "what NOT to do" section, each with excerpt citations and
   verbatim evidence quotes (``llm_fallback`` on failure).
5. **Grounding check** - deterministic validation of structure, citations,
   verbatim evidence, numbers, language/script, and forbidden content
   (medicine names, doses, diagnoses). Failure returns ``grounding_fallback``;
   any other failure keeps retrieved text out of logs and API responses and
   never produces unsourced advice.

Every fallback message is a fixed localized phrase that tells the caller to
use 108 / 112 for emergencies. The red-flag and fallback results carry no
condition and no sources.
"""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

from .constants import (
    GUIDANCE_MODE_GROUNDED,
    GUIDANCE_MODE_GROUNDING_FALLBACK,
    GUIDANCE_MODE_LLM_FALLBACK,
    GUIDANCE_MODE_NO_SOURCE,
    GUIDANCE_MODE_NONE,
    GUIDANCE_MODE_RED_FLAG,
)
from .guidance import (
    GuidanceFormatError,
    GroundingError,
    INSUFFICIENT,
    build_answer_prompt,
    build_extraction_prompt,
    parse_query_plan,
    validate_answer,
)
from .i18n import LanguageCatalog, LanguagePack
from .llm import LLMClient, LLMError
from .red_flags import detect_red_flag
from .retrieval import RetrievalError, RetrievedChunk, Retriever

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineResult:
    condition: str | None
    answer_steps: tuple[str, ...]
    sources: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    emergency: bool = False
    guidance_mode: str = GUIDANCE_MODE_NONE
    # Phase 4a dashboard diagnostics (never contain source text or quotes).
    red_flag: str | None = None
    retrieval_score: float | None = None
    grounding_removed: int = 0
    grounding_note: str | None = None
    fallback_reason: str | None = None


class GuidancePipeline(ABC):
    provider_names: Mapping[str, str] = MappingProxyType({})

    @abstractmethod
    async def answer(self, *, transcript: str, language: str) -> PipelineResult:
        """Return localized first-aid steps or a safe escalation for the transcript."""


class GroundedGuidancePipeline(GuidancePipeline):
    """Red-flag check -> LLM extraction -> Chroma retrieval -> grounded answer -> check."""

    def __init__(
        self,
        *,
        catalog: LanguageCatalog,
        retriever: Retriever,
        llm: LLMClient,
        top_k: int = 4,
        min_score: float = 0.2,
    ) -> None:
        self._catalog = catalog
        self._retriever = retriever
        self._llm = llm
        self._top_k = top_k
        self._min_score = min_score
        self.provider_names: Mapping[str, str] = MappingProxyType(
            {"llm": llm.name, "retrieval": retriever.name}
        )

    @staticmethod
    def _fallback(
        pack: LanguagePack,
        phrase_key: str,
        mode: str,
        *,
        reason: str,
        retrieval_score: float | None = None,
        grounding_removed: int = 0,
        grounding_note: str | None = None,
    ) -> PipelineResult:
        return PipelineResult(
            condition=None,
            answer_steps=(pack.phrase(phrase_key),),
            sources=(),
            emergency=False,
            guidance_mode=mode,
            retrieval_score=retrieval_score,
            grounding_removed=grounding_removed,
            grounding_note=grounding_note,
            fallback_reason=reason,
        )

    @staticmethod
    def _draft_item_count(data: Any) -> int:
        """Number of draft sentences (steps + avoid) dropped when grounding failed."""
        if not isinstance(data, dict):
            return 0
        total = 0
        for key in ("steps", "avoid"):
            items = data.get(key)
            if isinstance(items, list):
                total += len(items)
        return total

    @staticmethod
    def _top_score(chunks: list[RetrievedChunk] | None) -> float | None:
        scores = [round(float(c.score), 4) for c in (chunks or [])]
        return max(scores) if scores else None

    @staticmethod
    def _list_shape(value: Any) -> str:
        if isinstance(value, list):
            return str(len(value))
        return "missing" if value is None else type(value).__name__

    def _retrieval_backend(self) -> str:
        embedder = getattr(self._retriever, "embedder_name", "")
        fallback = bool(getattr(self._retriever, "embedder_is_fallback", False))
        if embedder:
            return f"{embedder}{'(fallback)' if fallback else ''}"
        return self._retriever.name

    async def _extract_plan(self, pack: LanguagePack, transcript: str):
        system, user = build_extraction_prompt(transcript=transcript, language=pack.code)
        data = await self._llm.generate_json(system=system, user=user, max_tokens=300)
        return parse_query_plan(data)

    async def answer(self, *, transcript: str, language: str) -> PipelineResult:
        pack = self._catalog.get_pack(language)
        text = (transcript or "").strip()
        if not text:
            return self._fallback(
                pack, "not_understood_retry", GUIDANCE_MODE_NONE, reason="blank_transcript"
            )

        # 1. Deterministic red-flag check: no LLM, no retrieval before escalation.
        red_flag = detect_red_flag(text)
        if red_flag is not None:
            logger.info(
                "Red flag category=%s language=%s; escalating to 108/112.",
                red_flag.category,
                language,
            )
            return PipelineResult(
                condition=None,
                answer_steps=(pack.phrase("red_flag_escalation"),),
                sources=(),
                emergency=True,
                guidance_mode=GUIDANCE_MODE_RED_FLAG,
                red_flag=red_flag.category,
                fallback_reason=None,
            )

        # 2. LLM query + condition extraction (transcript is untrusted JSON data).
        try:
            plan = await self._extract_plan(pack, text)
        except GuidanceFormatError as exc:
            logger.warning(
                "LLM query extraction rejected (%s) language=%s.", exc.code, language
            )
            return self._fallback(
                pack,
                "service_fallback",
                GUIDANCE_MODE_LLM_FALLBACK,
                reason=f"extraction_rejected:{exc.code}",
            )
        except LLMError as exc:
            logger.warning(
                "LLM query extraction failed (%s) language=%s.", exc.code, language
            )
            return self._fallback(
                pack, "service_fallback", GUIDANCE_MODE_LLM_FALLBACK, reason=exc.code
            )

        if not plan.query:
            logger.info("No first-aid query extracted for language=%s.", language)
            return self._fallback(
                pack, "no_source_fallback", GUIDANCE_MODE_NO_SOURCE, reason="empty_query"
            )

        # 3. Retrieval from official sources only, above the similarity threshold.
        try:
            chunks = await asyncio.to_thread(
                self._retriever.search,
                plan.query,
                top_k=self._top_k,
                min_score=self._min_score,
            )
        except RetrievalError as exc:
            logger.warning(
                "Source retrieval unavailable (%s) language=%s.", exc.code, language
            )
            return self._fallback(
                pack, "no_source_fallback", GUIDANCE_MODE_NO_SOURCE, reason=exc.code
            )

        retrieved_count = len(chunks or [])
        top_score = self._top_score(chunks)
        backend = self._retrieval_backend()
        relevant: list[RetrievedChunk] = []
        seen_ids: set[str] = set()
        for chunk in chunks or []:
            if chunk.chunk_id in seen_ids or not chunk.text.strip():
                continue
            if chunk.score < self._min_score:
                continue
            seen_ids.add(chunk.chunk_id)
            relevant.append(chunk)
            if len(relevant) >= self._top_k:
                break
        logger.info(
            "Retrieval count=%d relevant=%d top_score=%s min_score=%.3f "
            "embedder=%s language=%s.",
            retrieved_count,
            len(relevant),
            top_score,
            self._min_score,
            backend,
            language,
        )
        if not relevant:
            logger.info(
                "No retrieved source above threshold (language=%s, retrieval_count=%d, "
                "top_score=%s, min_score=%.3f, embedder=%s); escalating.",
                language,
                retrieved_count,
                top_score,
                self._min_score,
                backend,
            )
            return self._fallback(
                pack,
                "no_source_fallback",
                GUIDANCE_MODE_NO_SOURCE,
                reason="no_relevant_sources",
                retrieval_score=top_score,
            )

        # 4. Grounded answer generation using only the retrieved excerpts.
        excerpt_pairs = [(f"S{index}", chunk) for index, chunk in enumerate(relevant, 1)]
        excerpt_map = dict(excerpt_pairs)
        try:
            system, user = build_answer_prompt(
                transcript=text,
                language=language,
                language_name=pack.name,
                condition=plan.condition,
                excerpts=excerpt_pairs,
            )
            data = await self._llm.generate_json(system=system, user=user, max_tokens=1400)
        except LLMError as exc:
            logger.warning(
                "LLM answer generation failed (%s) language=%s retrieval_count=%d "
                "top_score=%s embedder=%s.",
                exc.code,
                language,
                len(relevant),
                top_score,
                backend,
            )
            return self._fallback(
                pack,
                "service_fallback",
                GUIDANCE_MODE_LLM_FALLBACK,
                reason=exc.code,
                retrieval_score=top_score,
            )

        # 5. Deterministic grounding check.
        try:
            verdict = validate_answer(data, excerpts=excerpt_map, language=language)
        except GroundingError as exc:
            steps_shape = self._list_shape(data.get("steps"))
            avoid_shape = self._list_shape(data.get("avoid"))
            logger.warning(
                "Grounding check rejected draft reason=%s detail=%s language=%s "
                "retrieval_count=%d top_score=%s embedder=%s steps=%s avoid=%s.",
                exc.code,
                str(exc),
                language,
                len(relevant),
                top_score,
                backend,
                steps_shape,
                avoid_shape,
            )
            return self._fallback(
                pack,
                "grounding_fallback",
                GUIDANCE_MODE_GROUNDING_FALLBACK,
                reason=f"grounding_rejected:{exc.code}",
                retrieval_score=top_score,
                grounding_removed=self._draft_item_count(data),
                grounding_note=f"rejected:{exc.code}",
            )

        if verdict is INSUFFICIENT:
            logger.info(
                "LLM reported insufficient source evidence (language=%s, "
                "retrieval_count=%d, top_score=%s, embedder=%s); escalating.",
                language,
                len(relevant),
                top_score,
                backend,
            )
            return self._fallback(
                pack,
                "no_source_fallback",
                GUIDANCE_MODE_NO_SOURCE,
                reason="insufficient_evidence",
                retrieval_score=top_score,
                grounding_note="not_run:insufficient_evidence",
            )

        steps = tuple(item.text for item in verdict.steps)
        answer_steps = steps
        if verdict.avoid:
            avoid_text = " ".join(
                " ".join(
                    [pack.phrase("avoid_prefix"), *(item.text for item in verdict.avoid)]
                ).split()
            )
            answer_steps = (*steps, avoid_text)

        cited_labels: list[str] = []
        for item in (*verdict.steps, *verdict.avoid):
            for label in item.sources:
                if label not in cited_labels:
                    cited_labels.append(label)
        sources = tuple(excerpt_map[label].citation() for label in cited_labels)

        logger.info(
            "Grounding check passed language=%s retrieval_count=%d top_score=%s "
            "embedder=%s steps=%d avoid=%d.",
            language,
            len(relevant),
            top_score,
            backend,
            len(verdict.steps),
            len(verdict.avoid),
        )
        return PipelineResult(
            condition=plan.condition,
            answer_steps=answer_steps,
            sources=sources,
            emergency=False,
            guidance_mode=GUIDANCE_MODE_GROUNDED,
            retrieval_score=top_score,
            grounding_removed=0,
            grounding_note="passed",
            fallback_reason=None,
        )
