"""ChromaDB retrieval tests over temporary local indexes (no network)."""

from __future__ import annotations

import logging
from pathlib import Path

import chromadb
import pytest

from app.config import Settings
from app.embeddings import embed_text
from app.retrieval import (
    ChromaRetriever,
    RetrievalUnavailableError,
    build_retriever,
)


def _build_index(chroma_dir: Path, name: str = "firstaid_sources") -> Path:
    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = client.get_or_create_collection(
        name=name, metadata={"hnsw:space": "cosine"}
    )
    docs = [
        (
            "burns::chunk::0000",
            "Cool a burn under clean running water for twenty minutes. "
            "Do not apply ice, butter, or toothpaste on a burn.",
            {"source_id": "burns", "title": "Burns first aid", "page": 2},
        ),
        (
            "heat::chunk::0000",
            "Move a person with heat stroke to a cool shaded place and call 108 or 112.",
            {"source_id": "heat", "title": "Heat first aid", "page": 1},
        ),
        (
            "choking::chunk::0000",
            "If a child is choking and cannot speak, give five back blows.",
            {"source_id": "choking", "title": "Choking first aid"},
        ),
    ]
    collection.add(
        ids=[item[0] for item in docs],
        embeddings=[embed_text(item[1]) for item in docs],
        documents=[item[1] for item in docs],
        metadatas=[
            {
                "source_id": meta["source_id"],
                "title": meta["title"],
                "publisher": "Test Health Authority",
                "url": f"https://health.example.gov.in/{meta['source_id']}",
                "published": "2024",
                "language": "en",
                "file": f"{meta['source_id']}.pdf",
                "format": "pdf",
                "sha256": "0" * 64,
                "page": meta.get("page", 0),
                "chunk_index": 0,
                "chunk_chars": len(text),
            }
            for _, text, meta in docs
        ],
    )
    return chroma_dir


def test_retrieval_returns_best_relevant_chunk_with_citation_metadata(tmp_path):
    chroma_dir = _build_index(tmp_path / "chroma")
    retriever = build_retriever(
        Settings(
            database_path=tmp_path / "t.db",
            retrieval_chroma_path=chroma_dir,
            embedding_model="lexical",
        )
    )
    assert retriever.name == "chroma:firstaid_sources"

    results = retriever.search(
        "burn under running water what not to put on a burn",
        top_k=3,
        min_score=0.1,
    )
    assert results
    assert results[0].chunk_id == "burns::chunk::0000"
    assert results[0].source_id == "burns"
    assert results[0].title == "Burns first aid"
    assert "running water" in results[0].text
    assert 0.0 <= results[0].score <= 1.0
    # Scores are non-increasing.
    assert [item.score for item in results] == sorted(
        (item.score for item in results), reverse=True
    )

    citation = results[0].citation()
    assert citation == {
        "chunk_id": "burns::chunk::0000",
        "source_id": "burns",
        "title": "Burns first aid",
        "publisher": "Test Health Authority",
        "url": "https://health.example.gov.in/burns",
        "published": "2024",
        "language": "en",
        "page": 2,
    }
    # Citation metadata never includes document text or the chunk's other fields.
    assert "text" not in citation
    for forbidden in ("document", "sha256", "file", "format"):
        assert forbidden not in citation
    assert "running water" not in repr(citation)


def test_retrieval_threshold_and_top_k_filtering(tmp_path):
    chroma_dir = _build_index(tmp_path / "chroma")
    retriever = ChromaRetriever(chroma_dir, "firstaid_sources")

    limited = retriever.search("burn", top_k=1, min_score=0.0)
    assert len(limited) == 1
    assert limited[0].chunk_id == "burns::chunk::0000"

    everything = retriever.search("burn heat choking", top_k=10, min_score=-1.0)
    assert len(everything) == 3
    assert len({item.chunk_id for item in everything}) == 3

    # An impossible threshold returns nothing instead of forcing a weak match.
    assert retriever.search("burn", top_k=4, min_score=0.9999) == []
    # Blank or punctuation-only queries are ignored safely.
    assert retriever.search("   ", top_k=4, min_score=0.0) == []
    assert retriever.search("!!! ???", top_k=4, min_score=0.0) == []


def test_retrieval_missing_index_or_collection_raises_unavailable(tmp_path):
    missing = ChromaRetriever(tmp_path / "does-not-exist")
    with pytest.raises(RetrievalUnavailableError) as excinfo:
        missing.search("burn", top_k=3, min_score=0.0)
    assert excinfo.value.code == "retrieval_index_missing"

    empty_dir = tmp_path / "empty-chroma"
    empty_dir.mkdir()
    with pytest.raises(RetrievalUnavailableError) as excinfo:
        ChromaRetriever(empty_dir).search("burn", top_k=3, min_score=0.0)
    assert excinfo.value.code == "retrieval_index_missing"

    chroma_dir = _build_index(tmp_path / "chroma")
    wrong_name = ChromaRetriever(chroma_dir, "collection_that_does_not_exist")
    with pytest.raises(RetrievalUnavailableError) as excinfo:
        wrong_name.search("burn", top_k=3, min_score=0.0)
    assert excinfo.value.code == "retrieval_collection_missing"


def test_chroma_retrieval_logs_count_top_score_and_embedder(tmp_path, caplog):
    chroma_dir = _build_index(tmp_path / "chroma")
    retriever = ChromaRetriever(chroma_dir, "firstaid_sources")

    with caplog.at_level(logging.INFO):
        results = retriever.search("burn under running water", top_k=3, min_score=0.1)

    assert results
    log_text = caplog.text
    assert f"returned={len(results)}" in log_text
    assert f"top_score={round(results[0].score, 4)}" in log_text
    assert "embedder=lexical-hash-768" in log_text
    assert "fallback=True" in log_text
    assert "burn under running water" not in log_text


def test_retrieval_empty_collection_returns_empty_list(tmp_path):
    chroma_dir = tmp_path / "empty-collection-chroma"
    client = chromadb.PersistentClient(path=str(chroma_dir))
    client.get_or_create_collection(
        name="firstaid_sources", metadata={"hnsw:space": "cosine"}
    )
    retriever = ChromaRetriever(chroma_dir, "firstaid_sources")
    assert retriever.search("burn", top_k=4, min_score=0.0) == []
