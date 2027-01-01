"""Tests for backend/ingest.py and the source manifest rules.

No network is used: documents are small local TXT / HTML / PDF fixtures and
ChromaDB writes to pytest's temporary directory.
"""

from __future__ import annotations

import math
from pathlib import Path

import chromadb
import pytest
import yaml

import ingest
from ingest import (
    ManifestError,
    IngestError,
    chunk_text,
    embed_text,
    extract_page_texts,
    ingest as run_ingest,
    load_manifest,
    main,
    sha256_file,
)

BURN_TEXT = (
    "Cool a burn under running water for twenty minutes. "
    "Do not apply ice, butter, or toothpaste on a burn. "
    "Cover the burn loosely with a clean cloth. "
    "Call 108 or 112 if the burn is large or deep."
)
HTML_TEXT = """<!doctype html>
<html>
  <head>
    <title>Heat first aid</title>
    <style>.hidden { color: red; }</style>
    <script>tracking-script-token("send", "pageview")</script>
  </head>
  <body>
    <h1>Heat stroke first aid</h1>
    <p>Move the person to a cool place and call 108 or 112.</p>
    <ul>
      <li>Loosen tight clothing and fan the person.</li>
      <li>Do not give cold drinks to an unconscious person.</li>
    </ul>
    <noscript>noscript-token should never be indexed</noscript>
  </body>
</html>
"""


def make_pdf_bytes(lines: list[str]) -> bytes:
    """Build a tiny single-page PDF with pypdf-readable Type1 text."""

    def escape(text: str) -> str:
        return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    parts = ["BT", "/F1 12 Tf", "72 720 Td"]
    for index, line in enumerate(lines):
        if index:
            parts.append("0 -16 Td")
        parts.append(f"({escape(line)}) Tj")
    parts.append("ET")
    content = "\n".join(parts).encode("latin-1")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length "
        + str(len(content)).encode("ascii")
        + b" >>\nstream\n"
        + content
        + b"\nendstream",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{number} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")
    xref_at = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    out.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_at}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(out)


def write_manifest(path: Path, sources: list[dict], *, version: object = 1) -> Path:
    path.write_text(
        yaml.safe_dump({"version": version, "sources": sources}, sort_keys=False),
        encoding="utf-8",
    )
    return path


def entry(source_id: str, file: str, **overrides) -> dict:
    data = {
        "id": source_id,
        "title": f"Official {source_id} first aid guidance",
        "publisher": "Test Public Health Authority",
        "url": f"https://health.example.gov.in/{source_id}",
        "published": "2024",
        "language": "en",
        "file": file,
        "sha256": None,
        "enabled": True,
    }
    data.update(overrides)
    return data


def build_corpus(tmp_path: Path) -> dict:
    sources_dir = tmp_path / "sources"
    sources_dir.mkdir()
    (sources_dir / "burns.txt").write_text(BURN_TEXT, encoding="utf-8")
    (sources_dir / "heat.html").write_text(HTML_TEXT, encoding="utf-8")
    (sources_dir / "snake.pdf").write_bytes(
        make_pdf_bytes(
            [
                "Snake bite first aid",
                "Keep the person calm and still.",
                "Do not cut, suck, or apply a tight band.",
                "Call 108 or 112 for emergency help.",
            ]
        )
    )
    txt_hash = sha256_file(sources_dir / "burns.txt")
    html_hash = sha256_file(sources_dir / "heat.html")
    sources = [
        entry("doc-burns", "burns.txt", title="Burns first aid", sha256=txt_hash),
        entry(
            "doc-heat",
            "heat.html",
            title="Heat first aid",
            format="HTML",
            sha256=html_hash,
        ),
        entry("doc-snake", "snake.pdf", title="Snake bite first aid"),
        entry(
            "doc-old",
            "old-missing.pdf",
            enabled=False,
            notes="Disabled entries must be ignored even when their file is absent.",
        ),
    ]
    manifest = write_manifest(sources_dir / "sources_manifest.yaml", sources)
    return {
        "dir": sources_dir,
        "manifest": manifest,
        "sources": sources,
        "txt_hash": txt_hash,
        "html_hash": html_hash,
    }


def collection_for(chroma_dir: Path, name: str = ingest.DEFAULT_COLLECTION):
    client = chromadb.PersistentClient(path=str(chroma_dir))
    return client.get_collection(name=name)


# ---------------------------------------------------------------------------
# Extraction, chunking, embeddings
# ---------------------------------------------------------------------------


def test_extract_pdf_html_and_text_pages(tmp_path):
    pdf = tmp_path / "sample.pdf"
    pdf.write_bytes(make_pdf_bytes(["Snake bite first aid", "Keep the person still."]))
    pdf_pages = extract_page_texts(pdf, "pdf")
    assert len(pdf_pages) == 1
    page_number, pdf_text = pdf_pages[0]
    assert page_number == 1
    assert "Snake bite first aid" in pdf_text
    assert "Keep the person still." in pdf_text

    html = tmp_path / "heat.html"
    html.write_text(HTML_TEXT, encoding="utf-8")
    html_pages = extract_page_texts(html, "html")
    assert len(html_pages) == 1 and html_pages[0][0] == 0
    html_text = html_pages[0][1]
    assert "Heat stroke first aid" in html_text
    assert "call 108 or 112" in html_text
    assert "Loosen tight clothing" in html_text
    # Script, style, and noscript content must never enter the index.
    for hidden in ("tracking-script-token", "color: red", "noscript-token"):
        assert hidden not in html_text

    plain = tmp_path / "note.txt"
    plain.write_text("  Cool the burn.  \r\n\r\n\r\nCall 108.  ", encoding="utf-8")
    assert extract_page_texts(plain, "txt") == [(0, "Cool the burn.\n\nCall 108.")]
    markdown = tmp_path / "note.md"
    markdown.write_text("\ufeff# Bleeding\n\nPress firmly.", encoding="utf-8")
    assert extract_page_texts(markdown, "md") == [(0, "# Bleeding\n\nPress firmly.")]

    blank = tmp_path / "blank.txt"
    blank.write_text(" \n\t\n", encoding="utf-8")
    assert extract_page_texts(blank, "txt") == []


def test_chunk_text_respects_size_overlap_and_order():
    words = [f"w{index:02d}" for index in range(40)]
    text = " ".join(words)
    chunks = chunk_text(text, max_chars=52, overlap_chars=12)

    assert len(chunks) >= 4
    assert all(0 < len(chunk) <= 52 for chunk in chunks)
    previous_end = -1
    for chunk in chunks:
        indexes = [words.index(word) for word in chunk.split()]
        assert indexes == list(range(indexes[0], indexes[-1] + 1))
        assert indexes[-1] > previous_end
        previous_end = indexes[-1]
    assert chunks[0].startswith("w00 ")
    assert chunks[-1].endswith(" w39")
    for left, right in zip(chunks, chunks[1:]):
        assert set(left.split()) & set(right.split()), "consecutive chunks must overlap"

    # A single over-long token is split so no chunk exceeds the limit.
    long_word = "a" * 100
    pieces = chunk_text(long_word, max_chars=50, overlap_chars=10)
    assert pieces == ["a" * 50, "a" * 50]

    assert chunk_text("", max_chars=50, overlap_chars=10) == []
    assert chunk_text("   \n ", max_chars=50, overlap_chars=10) == []
    with pytest.raises(ValueError):
        chunk_text("word " * 20, max_chars=49, overlap_chars=10)
    with pytest.raises(ValueError):
        chunk_text("word " * 20, max_chars=50, overlap_chars=50)
    with pytest.raises(ValueError):
        chunk_text("word " * 20, max_chars=50, overlap_chars=-1)


def test_embed_text_is_deterministic_normalized_and_multilingual():
    sentence = "Cool the burn under clean running water for twenty minutes."
    first = embed_text(sentence)
    second = embed_text(sentence)
    assert first == second
    assert len(first) == ingest.EMBEDDING_DIM
    assert math.isclose(sum(value * value for value in first), 1.0, rel_tol=1e-9)

    unrelated = embed_text("Keep the snake bite victim calm and still.")
    hindi = embed_text("बच्चे का हाथ जल गया है")
    assert len(hindi) == ingest.EMBEDDING_DIM
    assert math.isclose(sum(value * value for value in hindi), 1.0, rel_tol=1e-9)

    def cosine(left: list[float], right: list[float]) -> float:
        return sum(a * b for a, b in zip(left, right))

    related = embed_text("burn under running water")
    assert cosine(first, related) > cosine(first, unrelated) + 0.2
    assert cosine(first, unrelated) < 0.5
    # Punctuation-only input has no tokens and yields a zero vector safely.
    assert embed_text("!!! ... ???") == [0.0] * ingest.EMBEDDING_DIM


# ---------------------------------------------------------------------------
# Manifest validation
# ---------------------------------------------------------------------------


def test_load_manifest_accepts_enabled_entries_and_infers_format(tmp_path):
    sources = tmp_path / "sources"
    sources.mkdir()
    manifest = write_manifest(
        sources / "manifest.yaml",
        [
            entry("doc-txt", "a.TXT", format=""),
            entry("doc-html", "page.htm", format=""),
            entry("doc-pdf", "sub/guide.pdf", format=""),
            entry("doc-off", "../ignored.pdf", enabled=False),
        ],
    )
    loaded = load_manifest(manifest)
    assert [item.id for item in loaded] == ["doc-txt", "doc-html", "doc-pdf"]
    assert [item.file_format for item in loaded] == ["txt", "html", "pdf"]
    assert loaded[0].sha256 is None
    assert loaded[0].file == "a.TXT"
    assert loaded[2].file == "sub/guide.pdf"


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda data: data.update(version=2), "version"),
        (lambda data: data.update(sources={"a": 1}), "sources"),
        (lambda data: data["sources"].append(dict(data["sources"][0])), "Duplicate source id"),
        (lambda data: data["sources"][0].pop("title"), "missing required field"),
        (lambda data: data["sources"][0].update(url="ftp://example.org/x.pdf"), "url"),
        (lambda data: data["sources"][0].update(id="Bad ID!"), "invalid id"),
        (lambda data: data["sources"][0].update(file="../outside.txt"), "relative path"),
        (lambda data: data["sources"][0].update(sha256="abc123"), "64 hex"),
        (lambda data: data["sources"][0].update(format="docx"), "unsupported format"),
        (lambda data: data["sources"][0].update(enabled="yes"), "enabled"),
        (lambda data: data["sources"][0].update(published=""), "published"),
        (lambda data: data["sources"][0].update(file="sub/../../outside.txt"), "relative path"),
    ],
)
def test_manifest_rejects_invalid_entries(tmp_path, mutate, message):
    manifest = write_manifest(tmp_path / "manifest.yaml", [entry("doc-one", "one.txt")])
    raw = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    mutate(raw)
    manifest.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(ManifestError, match=message):
        load_manifest(manifest)


def test_manifest_handles_malformed_yaml_and_empty_enabled_list(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("version: 1\nsources: [unclosed\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="not valid YAML"):
        load_manifest(bad)

    not_mapping = tmp_path / "list.yaml"
    not_mapping.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ManifestError, match="YAML mapping"):
        load_manifest(not_mapping)

    missing = tmp_path / "missing.yaml"
    with pytest.raises(ManifestError, match="Could not read manifest"):
        load_manifest(missing)

    empty = write_manifest(
        tmp_path / "empty.yaml",
        [entry("doc-off", "x.txt", enabled=False)],
    )
    assert load_manifest(empty) == []
    with pytest.raises(IngestError, match="No enabled sources"):
        run_ingest(
            manifest_path=empty,
            chroma_path=tmp_path / "chroma",
        )


# ---------------------------------------------------------------------------
# ChromaDB ingestion
# ---------------------------------------------------------------------------


def test_ingest_builds_searchable_collection_with_provenance(tmp_path):
    corpus = build_corpus(tmp_path)
    chroma_dir = tmp_path / "chroma"

    report = run_ingest(
        manifest_path=corpus["manifest"],
        chroma_path=chroma_dir,
        chunk_chars=120,
        overlap_chars=20,
    )

    assert report.collection == "firstaid_sources"
    assert report.chroma_path == chroma_dir
    assert [item.id for item in report.sources] == ["doc-burns", "doc-heat", "doc-snake"]
    by_id = {item.id: item for item in report.sources}
    assert by_id["doc-burns"].status == "ingested"
    assert by_id["doc-burns"].sha256 == corpus["txt_hash"]
    assert by_id["doc-burns"].sha256_pinned is True
    assert by_id["doc-burns"].chunks >= 2
    assert by_id["doc-burns"].pages == 1
    assert by_id["doc-heat"].file_format == "html"
    assert by_id["doc-heat"].sha256 == corpus["html_hash"]
    assert by_id["doc-snake"].file_format == "pdf"
    assert by_id["doc-snake"].sha256_pinned is False
    assert len(by_id["doc-snake"].sha256 or "") == 64
    assert by_id["doc-snake"].pages == 1
    assert report.total_chunks == sum(item.chunks for item in report.sources)

    collection = collection_for(chroma_dir)
    assert collection.count() == report.total_chunks
    stored = collection.get(include=["documents", "metadatas"])
    ids = stored["ids"]
    assert len(ids) == len(set(ids)) == report.total_chunks
    assert all(
        item_id.startswith(("doc-burns::chunk::", "doc-heat::chunk::", "doc-snake::chunk::"))
        for item_id in ids
    )

    expected_hashes = {
        "doc-burns": corpus["txt_hash"],
        "doc-heat": corpus["html_hash"],
        "doc-snake": by_id["doc-snake"].sha256,
    }
    for metadata, document in zip(stored["metadatas"], stored["documents"]):
        assert metadata["source_id"] in expected_hashes
        assert metadata["sha256"] == expected_hashes[metadata["source_id"]]
        assert metadata["title"] in (
            "Burns first aid",
            "Heat first aid",
            "Snake bite first aid",
        )
        assert metadata["publisher"] == "Test Public Health Authority"
        assert metadata["url"].startswith("https://health.example.gov.in/doc-")
        assert metadata["published"] == "2024"
        assert metadata["language"] == "en"
        assert metadata["file"] in ("burns.txt", "heat.html", "snake.pdf")
        assert metadata["format"] in ("txt", "html", "pdf")
        assert isinstance(metadata["page"], int)
        assert isinstance(metadata["chunk_index"], int)
        assert 0 < metadata["chunk_chars"] <= 120
        assert 0 < len(document) <= 120
        for hidden in ("tracking-script-token", "color: red", "noscript-token"):
            assert hidden not in document

    # PDF and HTML chunks carry their own page numbers; HTML is a non-page source.
    pdf_chunks = [m for m in stored["metadatas"] if m["source_id"] == "doc-snake"]
    assert pdf_chunks and all(m["page"] == 1 and m["format"] == "pdf" for m in pdf_chunks)
    html_chunks = [m for m in stored["metadatas"] if m["source_id"] == "doc-heat"]
    assert html_chunks and all(m["page"] == 0 and m["format"] == "html" for m in html_chunks)

    # The collection is searchable with the same offline embedding function.
    result = collection.query(
        query_embeddings=[embed_text("cool a burn with running water")],
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )
    assert result["metadatas"][0][0]["source_id"] == "doc-burns"
    assert "running water" in result["documents"][0][0]
    assert result["distances"][0][0] <= result["distances"][0][-1] + 1e-9


def test_ingest_rebuild_removes_stale_chunks_and_is_idempotent(tmp_path):
    corpus = build_corpus(tmp_path)
    chroma_dir = tmp_path / "chroma"
    manifest_path = corpus["manifest"]
    sources = corpus["sources"]

    first = run_ingest(
        manifest_path=manifest_path,
        chroma_path=chroma_dir,
        chunk_chars=120,
        overlap_chars=20,
    )
    original_ids = set(collection_for(chroma_dir).get(include=[])["ids"])
    assert len(original_ids) == first.total_chunks

    # Disable the HTML source and rebuild: its chunks must disappear completely.
    for item in sources:
        if item["id"] == "doc-heat":
            item["enabled"] = False
    write_manifest(manifest_path, sources)

    second = run_ingest(
        manifest_path=manifest_path,
        chroma_path=chroma_dir,
        chunk_chars=120,
        overlap_chars=20,
    )
    assert [item.id for item in second.sources] == ["doc-burns", "doc-snake"]
    assert second.total_chunks < first.total_chunks
    assert collection_for(chroma_dir).count() == second.total_chunks
    remaining_ids = set(collection_for(chroma_dir).get(include=[])["ids"])
    assert remaining_ids == {
        item_id for item_id in original_ids if not item_id.startswith("doc-heat::")
    }

    # Re-running with no manifest changes does not append duplicates.
    third = run_ingest(
        manifest_path=manifest_path,
        chroma_path=chroma_dir,
        chunk_chars=120,
        overlap_chars=20,
    )
    assert third.total_chunks == second.total_chunks
    assert collection_for(chroma_dir).count() == second.total_chunks
    assert set(collection_for(chroma_dir).get(include=[])["ids"]) == remaining_ids


def test_sha_mismatch_or_empty_source_aborts_before_touching_index(tmp_path):
    corpus = build_corpus(tmp_path)
    chroma_dir = tmp_path / "chroma"
    manifest_path = corpus["manifest"]
    sources = corpus["sources"]
    run_ingest(manifest_path=manifest_path, chroma_path=chroma_dir, chunk_chars=120, overlap_chars=20)
    before = collection_for(chroma_dir)
    count_before = before.count()
    ids_before = before.get(include=[])["ids"]

    # Tampering with a pinned document fails and leaves the old index intact.
    burns = corpus["dir"] / "burns.txt"
    burns.write_text(BURN_TEXT + " TAMPERED-CONTENT", encoding="utf-8")
    with pytest.raises(IngestError, match="SHA-256 mismatch for burns.txt"):
        run_ingest(manifest_path=manifest_path, chroma_path=chroma_dir, chunk_chars=120, overlap_chars=20)
    assert collection_for(chroma_dir).count() == count_before
    assert collection_for(chroma_dir).get(include=[])["ids"] == ids_before
    stored_docs = collection_for(chroma_dir).get(include=["documents"])["documents"]
    assert all("TAMPERED-CONTENT" not in doc for doc in stored_docs)

    # A source with no extractable text is rejected (scanned/blank documents).
    burns.write_text(BURN_TEXT, encoding="utf-8")
    blank = corpus["dir"] / "blank.txt"
    blank.write_text("   \n\t \n", encoding="utf-8")
    sources.append(entry("doc-blank", "blank.txt", sha256=sha256_file(blank)))
    write_manifest(manifest_path, sources)
    with pytest.raises(IngestError, match="produced no text chunks"):
        run_ingest(manifest_path=manifest_path, chroma_path=chroma_dir, chunk_chars=120, overlap_chars=20)
    assert collection_for(chroma_dir).count() == count_before
    assert collection_for(chroma_dir).get(include=[])["ids"] == ids_before


def test_missing_sources_require_skip_missing_flag(tmp_path):
    corpus = build_corpus(tmp_path)
    sources_dir = corpus["dir"]
    sources = [item for item in corpus["sources"] if item["id"] != "doc-old"]
    sources.append(entry("doc-ghost", "ghost.txt", title="Not downloaded yet"))
    manifest_path = write_manifest(sources_dir / "sources_manifest.yaml", sources)
    chroma_dir = tmp_path / "chroma"

    with pytest.raises(IngestError, match=r"Missing source file 'ghost.txt'") as missing:
        run_ingest(manifest_path=manifest_path, chroma_path=chroma_dir)
    assert "--skip-missing" in str(missing.value)
    assert not chroma_dir.exists()

    report = run_ingest(
        manifest_path=manifest_path,
        chroma_path=chroma_dir,
        skip_missing=True,
        chunk_chars=120,
        overlap_chars=20,
    )
    statuses = {item.id: item.status for item in report.sources}
    assert statuses["doc-ghost"] == "missing"
    assert statuses["doc-burns"] == "ingested"
    ghost = next(item for item in report.sources if item.id == "doc-ghost")
    assert ghost.chunks == 0 and ghost.pages == 0
    assert "ghost.txt" in ghost.message and "https://health.example.gov.in/doc-ghost" in ghost.message
    assert collection_for(chroma_dir).count() == report.total_chunks

    # When every enabled file is missing, even --skip-missing fails clearly.
    only_missing = write_manifest(sources_dir / "only-missing.yaml", [entry("doc-ghost", "ghost.txt")])
    with pytest.raises(IngestError, match="No documents were ingested"):
        run_ingest(
            manifest_path=only_missing,
            chroma_path=tmp_path / "other-chroma",
            skip_missing=True,
        )


def test_ingest_accepts_custom_sources_dir_and_chunk_parameters(tmp_path):
    corpus = build_corpus(tmp_path)
    moved = tmp_path / "moved-manifest"
    moved.mkdir()
    custom_manifest = moved / "manifest.yaml"
    custom_manifest.write_text(corpus["manifest"].read_text(encoding="utf-8"), encoding="utf-8")

    report = run_ingest(
        manifest_path=custom_manifest,
        sources_dir=corpus["dir"],
        chroma_path=tmp_path / "custom-chroma",
        collection_name="test_sources",
        chunk_chars=90,
        overlap_chars=15,
    )
    assert report.collection == "test_sources"
    collection = collection_for(tmp_path / "custom-chroma", "test_sources")
    assert collection.count() == report.total_chunks
    chunk_meta = collection.get(include=["metadatas"])["metadatas"]
    assert all(meta["chunk_chars"] <= 90 for meta in chunk_meta)

    with pytest.raises(ValueError, match="at least 3"):
        run_ingest(manifest_path=corpus["manifest"], chroma_path=tmp_path / "x", collection_name="ab")
    with pytest.raises(ValueError, match="at least 50"):
        run_ingest(manifest_path=corpus["manifest"], chroma_path=tmp_path / "x", chunk_chars=49)
    with pytest.raises(ValueError, match="overlap_chars"):
        run_ingest(
            manifest_path=corpus["manifest"],
            chroma_path=tmp_path / "x",
            chunk_chars=100,
            overlap_chars=100,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_reports_success_hints_and_errors(tmp_path, capsys):
    corpus = build_corpus(tmp_path)
    chroma_dir = tmp_path / "cli-chroma"

    exit_code = main(
        [
            "--manifest",
            str(corpus["manifest"]),
            "--chroma-dir",
            str(chroma_dir),
            "--chunk-chars",
            "120",
            "--overlap-chars",
            "20",
        ]
    )
    out = capsys.readouterr()
    assert exit_code == 0
    assert "Ingested" in out.out
    assert "collection 'firstaid_sources'" in out.out
    assert "OK    doc-burns" in out.out
    assert "sha256=" in out.out and "(pinned)" in out.out
    assert "NOT pinned" in out.out
    assert "sha256" in out.out and "doc-snake" in out.out
    assert out.err == ""

    # A missing file makes the CLI exit 1 with a clear error and hint.
    sources = [item for item in corpus["sources"] if item["id"] != "doc-old"]
    sources.append(entry("doc-ghost", "ghost.txt"))
    manifest = write_manifest(corpus["dir"] / "with-ghost.yaml", sources)
    exit_code = main(["--manifest", str(manifest), "--chroma-dir", str(chroma_dir)])
    out = capsys.readouterr()
    assert exit_code == 1
    assert out.out == ""
    assert "error:" in out.err and "ghost.txt" in out.err

    # --skip-missing prints a SKIP line and succeeds.
    exit_code = main(
        [
            "--manifest",
            str(manifest),
            "--chroma-dir",
            str(chroma_dir),
            "--skip-missing",
            "--chunk-chars",
            "120",
            "--overlap-chars",
            "20",
        ]
    )
    out = capsys.readouterr()
    assert exit_code == 0
    assert "SKIP  doc-ghost" in out.out
    assert "OK    doc-burns" in out.out
