"""Text embeddings shared by ingestion and retrieval.

Primary backend: a free multilingual sentence-transformers model (default
``sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`` — chosen over
``intfloat/multilingual-e5-small`` because on the bundled corpus its relevant
scores 0.46–0.72 cleanly clear unrelated 0.14–0.46, while e5 overlapped;
configurable with ``EMBEDDING_MODEL``).
It is loaded lazily on first use and runs locally on CPU.

Automatic fallback: if the model or library cannot be loaded (offline, first
run without download, missing package), we log a warning and use the
deterministic offline lexical hashing embedder instead. The lexical embedder
hashes word, character-trigram, and word-bigram features into a fixed-size
vector (with signed hashing), needs no network or model download, and is
Unicode-aware so Devanagari, Bengali, and other Indic scripts work.

The same embedder must be used when building the ChromaDB index and when
querying it; a model-built index queried with the lexical fallback (or vice
versa) fails safely with a retrieval error instead of mixing vector spaces.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
import unicodedata
from typing import Any, Protocol, Sequence

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 768
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
LEXICAL_EMBEDDER_NAME = "lexical-hash-768"


def tokenize(text: str) -> list[str]:
    """Unicode-aware word tokens that keep Indic combining marks attached."""

    normalized = unicodedata.normalize("NFKC", text).lower()
    tokens: list[str] = []
    buffer: list[str] = []
    for char in normalized:
        category = unicodedata.category(char)
        if category[0] in ("L", "N", "M"):
            buffer.append(char)
        elif buffer:
            tokens.append("".join(buffer))
            buffer.clear()
    if buffer:
        tokens.append("".join(buffer))
    return tokens


def _feature_hash(feature: str) -> int:
    digest = hashlib.blake2b(
        feature.encode("utf-8"), digest_size=8, person=b"firstaid"
    ).digest()
    return int.from_bytes(digest, "little")


def embed_text(text: str, *, dim: int = EMBEDDING_DIM) -> list[float]:
    """Return a normalized deterministic hashing embedding for ``text``.

    The vector for text with no word tokens (for example punctuation only) is
    all zeros. Retrieval treats a zero query as empty rather than querying.
    """

    if dim <= 0:
        raise ValueError("dim must be positive")
    tokens = tokenize(text)
    vector = [0.0] * dim

    def add(feature: str, weight: float) -> None:
        hashed = _feature_hash(feature)
        index = hashed % dim
        sign = 1.0 if (hashed >> 63) & 1 else -1.0
        vector[index] += sign * weight

    for token in tokens:
        add("w:" + token, 1.0)
        padded = f"^{token}$"
        for start in range(len(padded) - 2):
            add("c:" + padded[start : start + 3], 0.35)
    for left, right in zip(tokens, tokens[1:]):
        add("b:" + left + "\x1f" + right, 0.6)

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]


class Embedder(Protocol):
    """Common interface for the model embedder and the lexical fallback."""

    name: str
    dim: int

    def embed(self, text: str, *, kind: str = "passage") -> list[float]:
        ...

    def embed_many(
        self, texts: Sequence[str], *, kind: str = "passage"
    ) -> list[list[float]]:
        ...


class LexicalEmbedder:
    """Offline deterministic fallback (no network, no model download)."""

    name = LEXICAL_EMBEDDER_NAME
    dim = EMBEDDING_DIM
    is_fallback = True

    def embed(self, text: str, *, kind: str = "passage") -> list[float]:
        return embed_text(text)

    def embed_many(
        self, texts: Sequence[str], *, kind: str = "passage"
    ) -> list[list[float]]:
        return [embed_text(text) for text in texts]


class SentenceTransformerEmbedder:
    """Multilingual sentence-transformers model running locally on CPU."""

    def __init__(self, model_name: str, model: Any) -> None:
        self.model_name = model_name
        self.name = f"sentence-transformers:{model_name}"
        self.is_fallback = False
        self._model = model
        getter = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension"
        )
        self.dim = int(getter())
        # E5 models expect "query: " / "passage: " prefixes for best results.
        self._use_e5_prefix = "e5" in model_name.lower()

    def _prepare(self, text: str, kind: str) -> str:
        value = text or ""
        if not self._use_e5_prefix:
            return value
        return ("query: " if kind == "query" else "passage: ") + value

    def embed(self, text: str, *, kind: str = "passage") -> list[float]:
        return self.embed_many([text], kind=kind)[0]

    def embed_many(
        self, texts: Sequence[str], *, kind: str = "passage"
    ) -> list[list[float]]:
        if not texts:
            return []
        prepared = [self._prepare(text, kind) for text in texts]
        vectors = self._model.encode(
            prepared,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [[float(value) for value in vector] for vector in vectors]


_EMBEDDER_CACHE: dict[str, Embedder] = {}
_EMBEDDER_LOCK = threading.Lock()


def load_embedder(model_name: str | None = None) -> Embedder:
    """Return the configured model embedder, or the lexical fallback on failure."""

    configured = (
        model_name
        if model_name is not None
        else os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    )
    name = (configured or "").strip()
    if not name or name.lower() == "lexical":
        logger.info(
            "Embedding backend=lexical (%s, dim=%d) selected by configuration.",
            LEXICAL_EMBEDDER_NAME,
            EMBEDDING_DIM,
        )
        return LexicalEmbedder()

    with _EMBEDDER_LOCK:
        cached = _EMBEDDER_CACHE.get(name)
        if cached is not None:
            return cached
        try:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(name, device="cpu")
            embedder: Embedder = SentenceTransformerEmbedder(name, model)
            logger.info(
                "Embedding backend=sentence-transformers model=%s dim=%d loaded.",
                name,
                embedder.dim,
            )
        except Exception as exc:  # missing package, no network, bad model name
            logger.warning(
                "Embedding model '%s' could not be loaded (%s); "
                "falling back to the offline lexical embedder (%s, dim=%d).",
                name,
                type(exc).__name__,
                LEXICAL_EMBEDDER_NAME,
                EMBEDDING_DIM,
            )
            embedder = LexicalEmbedder()
        _EMBEDDER_CACHE[name] = embedder
        return embedder
