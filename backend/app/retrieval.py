"""ChromaDB retrieval over the locally ingested official sources.

The index is built by ``backend/ingest.py`` in ``data/chroma`` (collection
``firstaid_sources`` by default). This module only reads it. Queries are
embedded with the same deterministic offline embedder used at ingestion time
(``app.embeddings.embed_text``).

Safety rules:
* Only chunks scoring at or above the caller-provided similarity threshold are
  returned; everything else is treated as "no source".
* A missing/unreadable index raises ``RetrievalUnavailableError`` so the call
  pipeline can use its safe localized fallback instead of guessing.
* Retrieved chunk text is used only in the server-side LLM prompt. The
  ``citation()`` metadata returned to logs/API contains provenance fields
  (title, publisher, url, published, language, page) and never the chunk text.
"""

from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

from .config import Settings
from .embeddings import Embedder, LexicalEmbedder, load_embedder

logger = logging.getLogger(__name__)


class RetrievalError(RuntimeError):
    """Base class for retrieval failures."""

    def __init__(self, message: str, *, code: str = "retrieval_error") -> None:
        super().__init__(message)
        self.code = code


class RetrievalUnavailableError(RetrievalError):
    """The local source index is missing or could not be queried."""


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    score: float
    source_id: str
    title: str
    publisher: str
    url: str
    published: str
    language: str
    page: int | None = None

    def citation(self) -> dict[str, Any]:
        """Provenance metadata safe for API responses and SQLite logs.

        Deliberately excludes the chunk text and evidence quotes: raw source
        content must never be served to the browser or written to logs.
        """

        return {
            "chunk_id": self.chunk_id,
            "source_id": self.source_id,
            "title": self.title,
            "publisher": self.publisher,
            "url": self.url,
            "published": self.published,
            "language": self.language,
            "page": self.page,
        }


class Retriever(ABC):
    name: str = "base-retriever"

    @abstractmethod
    def search(
        self,
        query: str,
        *,
        top_k: int = 4,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        """Return chunks at or above ``min_score``, best first."""


def _text(metadata: dict[str, Any], key: str) -> str:
    value = metadata.get(key)
    return "" if value is None else str(value)


def _page(metadata: dict[str, Any]) -> int | None:
    value = metadata.get("page")
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


class ChromaRetriever(Retriever):
    """Read-only cosine-similarity retrieval from a persistent Chroma index."""

    def __init__(
        self,
        chroma_path: Path | str,
        collection_name: str = "firstaid_sources",
        embedder: Embedder | None = None,
    ) -> None:
        self._chroma_path = Path(chroma_path)
        self._collection_name = collection_name
        self._embedder: Embedder = embedder or LexicalEmbedder()
        self.name = f"chroma:{collection_name}"
        self._lock = threading.RLock()
        self._client: Any | None = None

    @property
    def embedder_name(self) -> str:
        return self._embedder.name

    @property
    def embedder_is_fallback(self) -> bool:
        return bool(getattr(self._embedder, "is_fallback", False))

    def _collection(self) -> Any:
        with self._lock:
            if not self._chroma_path.is_dir() or not any(self._chroma_path.iterdir()):
                raise RetrievalUnavailableError(
                    "Source index is not available. Run ingest.py first.",
                    code="retrieval_index_missing",
                )
            try:
                if self._client is None:
                    self._client = chromadb.PersistentClient(path=str(self._chroma_path))
                return self._client.get_collection(self._collection_name)
            except Exception as exc:
                raise RetrievalUnavailableError(
                    "Source index collection is not available.",
                    code="retrieval_collection_missing",
                ) from exc

    def search(
        self,
        query: str,
        *,
        top_k: int = 4,
        min_score: float = 0.0,
    ) -> list[RetrievedChunk]:
        cleaned = " ".join((query or "").split())
        if not cleaned or top_k < 1:
            return []
        vector = self._embedder.embed(cleaned, kind="query")
        if not any(vector):
            logger.info(
                "Retrieval skipped: query embedding is empty (embedder=%s).",
                self._embedder.name,
            )
            return []

        with self._lock:
            collection = self._collection()
            try:
                if collection.count() == 0:
                    logger.info(
                        "Retrieval skipped: collection '%s' is empty (embedder=%s).",
                        self._collection_name,
                        self._embedder.name,
                    )
                    return []
                raw = collection.query(
                    query_embeddings=[vector],
                    n_results=int(top_k),
                    include=["documents", "metadatas", "distances"],
                )
            except RetrievalUnavailableError:
                raise
            except Exception as exc:
                logger.warning(
                    "Chroma query failed (%s: %s) embedder=%s dim=%d min_score=%.3f.",
                    type(exc).__name__,
                    str(exc)[:200],
                    self._embedder.name,
                    len(vector),
                    min_score,
                )
                raise RetrievalUnavailableError(
                    "Could not query the source index.", code="retrieval_query_failed"
                ) from exc

        ids = list((raw.get("ids") or [[]])[0] or [])
        documents = list((raw.get("documents") or [[]])[0] or [])
        metadatas = list((raw.get("metadatas") or [[]])[0] or [])
        distances = list((raw.get("distances") or [[]])[0] or [])

        results: list[RetrievedChunk] = []
        seen: set[str] = set()
        for chunk_id, document, metadata, distance in zip(ids, documents, metadatas, distances):
            if chunk_id in seen:
                continue
            try:
                score = 1.0 - float(distance)
            except (TypeError, ValueError):
                continue
            score = max(-1.0, min(1.0, score))
            if score < min_score:
                continue
            seen.add(str(chunk_id))
            meta = metadata if isinstance(metadata, dict) else {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    text=str(document or ""),
                    score=score,
                    source_id=_text(meta, "source_id"),
                    title=_text(meta, "title"),
                    publisher=_text(meta, "publisher"),
                    url=_text(meta, "url"),
                    published=_text(meta, "published"),
                    language=_text(meta, "language"),
                    page=_page(meta),
                )
            )
        results.sort(key=lambda chunk: chunk.score, reverse=True)
        limited = results[:top_k]
        raw_scores: list[float] = []
        for distance in distances:
            try:
                raw_scores.append(max(-1.0, min(1.0, 1.0 - float(distance))))
            except (TypeError, ValueError):
                continue
        logger.info(
            "Chroma retrieval candidates=%d returned=%d top_score=%s "
            "min_score=%.3f top_k=%d embedder=%s fallback=%s.",
            len(ids),
            len(limited),
            round(max(raw_scores), 4) if raw_scores else None,
            min_score,
            int(top_k),
            self._embedder.name,
            self.embedder_is_fallback,
        )
        return limited


def build_retriever(settings: Settings) -> ChromaRetriever:
    return ChromaRetriever(
        settings.retrieval_chroma_path,
        settings.retrieval_collection,
        embedder=load_embedder(settings.embedding_model),
    )
