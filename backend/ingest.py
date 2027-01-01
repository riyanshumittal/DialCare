#!/usr/bin/env python3
"""Ingest official first-aid sources into a local ChromaDB collection.

Sources are described in ``data/sources/sources_manifest.yaml`` and stored as
original files in ``data/sources/``. This script:

1. validates the manifest (id, title, publisher, url, published, language,
   file, optional format + pinned sha256);
2. verifies each file's SHA-256 when pinned, extracts text from PDF / HTML /
   Markdown / plain text, and splits it into overlapping chunks with page
   metadata;
3. embeds chunks with a deterministic local hashing embedder (no network, no
   model download) and rebuilds the ``firstaid_sources`` ChromaDB collection in
   ``data/chroma``. Each run rebuilds the collection from scratch, so removed
   or disabled sources never leave stale chunks behind.

This script only builds the local index. Retrieval, thresholds, and guidance
generation are wired into the call flow in a later phase.

Run from ``backend/`` with the backend virtualenv:

    .\\.venv\\Scripts\\python.exe ingest.py

On macOS / Linux: ``.venv/bin/python ingest.py``. If the source files have not
been downloaded yet the command exits with a clear error; pass
``--skip-missing`` to build from whichever enabled files are present.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Sequence

import chromadb
import yaml
from pypdf import PdfReader

from app.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    EMBEDDING_DIM,
    Embedder,
    embed_text,
    load_embedder,
    tokenize,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST_PATH = REPO_ROOT / "data" / "sources" / "sources_manifest.yaml"
DEFAULT_CHROMA_PATH = REPO_ROOT / "data" / "chroma"
DEFAULT_COLLECTION = "firstaid_sources"
DEFAULT_CHUNK_CHARS = 900
DEFAULT_OVERLAP_CHARS = 150
SUPPORTED_FORMATS = frozenset({"pdf", "html", "txt", "md"})
_FORMAT_ALIASES = {"htm": "html", "markdown": "md"}
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,79}$")


class IngestError(RuntimeError):
    """A source file or manifest could not be ingested safely."""


class ManifestError(IngestError):
    """The source manifest is missing fields or has invalid values."""


@dataclass(frozen=True)
class SourceEntry:
    id: str
    title: str
    publisher: str
    url: str
    published: str
    language: str
    file: str
    file_format: str
    sha256: str | None
    notes: str = ""


@dataclass(frozen=True)
class SourceReport:
    id: str
    file: str
    file_format: str
    status: str  # "ingested" | "missing"
    pages: int = 0
    chunks: int = 0
    sha256: str | None = None
    sha256_pinned: bool = False
    message: str = ""


@dataclass(frozen=True)
class IngestReport:
    manifest_path: Path
    chroma_path: Path
    collection: str
    total_chunks: int
    sources: tuple[SourceReport, ...]
    embedder: str = ""


@dataclass(frozen=True)
class _ChunkRecord:
    id: str
    document: str
    metadata: dict[str, Any]


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------


class _HTMLTextExtractor(HTMLParser):
    _SKIP = frozenset({"script", "style", "noscript", "svg", "template"})
    _BLOCK = frozenset(
        {
            "address",
            "article",
            "aside",
            "blockquote",
            "br",
            "dd",
            "div",
            "dl",
            "dt",
            "figcaption",
            "figure",
            "footer",
            "h1",
            "h2",
            "h3",
            "h4",
            "h5",
            "h6",
            "header",
            "hr",
            "li",
            "main",
            "nav",
            "ol",
            "p",
            "pre",
            "section",
            "table",
            "td",
            "th",
            "tr",
            "ul",
        }
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self._SKIP:
            self._skip_depth += 1
        elif self._skip_depth == 0 and tag in self._BLOCK:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self._SKIP:
            if self._skip_depth:
                self._skip_depth -= 1
        elif self._skip_depth == 0 and tag in self._BLOCK:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def text(self) -> str:
        return "".join(self._parts)


def _normalize_text(raw: str) -> str:
    text = (
        raw.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\xa0", " ")
        .replace("\u200b", "")
        .replace("\ufeff", "")
    )
    lines = [re.sub(r"[ \t\f\v]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def extract_page_texts(path: Path, file_format: str) -> list[tuple[int, str]]:
    """Return ``[(page_number, text), ...]``; non-paginated formats use page 0."""

    fmt = file_format.lower()
    if fmt == "pdf":
        try:
            reader = PdfReader(str(path))
            if reader.is_encrypted:
                try:
                    reader.decrypt("")
                except Exception as exc:  # pragma: no cover - depends on PDF encryption
                    raise IngestError(
                        f"PDF is encrypted and cannot be read: {path.name}"
                    ) from exc
            pages: list[tuple[int, str]] = []
            for index, page in enumerate(reader.pages, start=1):
                try:
                    raw = page.extract_text() or ""
                except Exception as exc:
                    raise IngestError(
                        f"Could not extract text from {path.name} page {index}: {exc}"
                    ) from exc
                cleaned = _normalize_text(raw)
                if cleaned:
                    pages.append((index, cleaned))
            return pages
        except IngestError:
            raise
        except Exception as exc:
            raise IngestError(f"Could not read PDF {path.name}: {exc}") from exc

    if fmt == "html":
        try:
            markup = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise IngestError(f"Could not read HTML file {path.name} as UTF-8: {exc}") from exc
        parser = _HTMLTextExtractor()
        try:
            parser.feed(markup)
            parser.close()
        except Exception as exc:
            raise IngestError(f"Could not parse HTML file {path.name}: {exc}") from exc
        cleaned = _normalize_text(parser.text())
        return [(0, cleaned)] if cleaned else []

    if fmt in ("txt", "md"):
        try:
            raw = path.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise IngestError(f"Could not read {path.name} as UTF-8 text: {exc}") from exc
        cleaned = _normalize_text(raw)
        return [(0, cleaned)] if cleaned else []

    raise IngestError(f"Unsupported source format '{file_format}' for {path.name}.")


# ---------------------------------------------------------------------------
# Chunking and local embeddings
# ---------------------------------------------------------------------------


def chunk_text(
    text: str,
    *,
    max_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[str]:
    """Split text into overlapping word-boundary chunks of at most ``max_chars``."""

    if max_chars < 50:
        raise ValueError("max_chars must be at least 50.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must be >= 0 and smaller than max_chars.")

    words = text.split()
    if not words:
        return []

    chunks: list[str] = []
    start = 0
    total = len(words)
    while start < total:
        end = start
        length = 0
        while end < total:
            word = words[end]
            added = len(word) + (1 if end > start else 0)
            if end > start and length + added > max_chars:
                break
            length += added
            end += 1

        piece = " ".join(words[start:end])
        while len(piece) > max_chars:
            chunks.append(piece[:max_chars])
            piece = piece[max_chars:]
        if piece:
            chunks.append(piece)

        if end >= total:
            break

        if overlap_chars == 0:
            next_start = end
        else:
            back = end
            overlap_len = 0
            while back > start + 1:
                word_len = len(words[back - 1])
                candidate = overlap_len + word_len + (1 if overlap_len > 0 else 0)
                if candidate > overlap_chars:
                    break
                overlap_len = candidate
                back -= 1
            next_start = back if back < end else end
            if next_start <= start:
                next_start = start + 1
        start = next_start
    return chunks


# ``embed_text`` and ``tokenize`` are re-exported from app.embeddings so the
# ingestion CLI and the online retriever always share one embedding function.


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def _clean_str(value: Any) -> str:
    return "" if value is None else str(value).strip()


def load_manifest(
    manifest_path: Path | str, *, sources_dir: Path | str | None = None
) -> list[SourceEntry]:
    """Load and validate enabled manifest entries."""

    path = Path(manifest_path)
    try:
        raw_text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        raise ManifestError(f"Could not read manifest {path}: {exc}") from exc
    try:
        data = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ManifestError(f"Manifest is not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ManifestError("Manifest must be a YAML mapping with 'version' and 'sources'.")
    if data.get("version") != 1:
        raise ManifestError("Manifest 'version' must be 1.")
    raw_sources = data.get("sources")
    if not isinstance(raw_sources, list):
        raise ManifestError("Manifest 'sources' must be a list.")

    base_dir = Path(sources_dir).resolve() if sources_dir is not None else path.resolve().parent
    entries: list[SourceEntry] = []
    seen_ids: set[str] = set()

    for index, raw in enumerate(raw_sources):
        label = f"sources[{index}]"
        if not isinstance(raw, dict):
            raise ManifestError(f"{label} must be a mapping.")
        source_id = _clean_str(raw.get("id"))
        if not source_id:
            raise ManifestError(f"{label} is missing 'id'.")
        if not _SOURCE_ID_RE.fullmatch(source_id):
            raise ManifestError(
                f"{label} has invalid id '{source_id}': use 2-80 lowercase letters, digits, '.', '_' or '-'."
            )
        if source_id in seen_ids:
            raise ManifestError(f"Duplicate source id '{source_id}'.")
        seen_ids.add(source_id)

        enabled = raw.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ManifestError(
                f"Source '{source_id}' field 'enabled' must be true or false."
            )
        if not enabled:
            continue

        missing = [
            name
            for name in ("title", "publisher", "url", "published", "language", "file")
            if not _clean_str(raw.get(name))
        ]
        if missing:
            raise ManifestError(
                f"Source '{source_id}' is missing required field(s): {', '.join(missing)}."
            )

        url = _clean_str(raw.get("url"))
        if not url.startswith(("http://", "https://")):
            raise ManifestError(
                f"Source '{source_id}' has an invalid 'url' (must start with http:// or https://)."
            )

        file_value = _clean_str(raw.get("file")).replace("\\", "/")
        relative = Path(file_value)
        if relative.is_absolute() or ".." in relative.parts:
            raise ManifestError(
                f"Source '{source_id}' file must be a relative path inside the sources directory."
            )
        resolved = (base_dir / relative).resolve()
        try:
            resolved.relative_to(base_dir)
        except ValueError as exc:
            raise ManifestError(
                f"Source '{source_id}' file escapes the sources directory."
            ) from exc

        fmt = _clean_str(raw.get("format")).lower()
        if not fmt:
            fmt = relative.suffix.lower().lstrip(".")
        fmt = _FORMAT_ALIASES.get(fmt, fmt)
        if fmt not in SUPPORTED_FORMATS:
            raise ManifestError(
                f"Source '{source_id}' has unsupported format '{fmt or '(none)'}'. "
                "Supported formats: pdf, html, txt, md."
            )

        sha_raw = _clean_str(raw.get("sha256")).lower()
        sha256: str | None = None
        if sha_raw:
            if not _HEX64_RE.fullmatch(sha_raw):
                raise ManifestError(
                    f"Source '{source_id}' field 'sha256' must be 64 hex characters, or blank until pinned."
                )
            sha256 = sha_raw

        entries.append(
            SourceEntry(
                id=source_id,
                title=_clean_str(raw.get("title")),
                publisher=_clean_str(raw.get("publisher")),
                url=url,
                published=_clean_str(raw.get("published")),
                language=_clean_str(raw.get("language")).lower(),
                file=relative.as_posix(),
                file_format=fmt,
                sha256=sha256,
                notes=_clean_str(raw.get("notes")),
            )
        )
    return entries


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Ingestion
# ---------------------------------------------------------------------------


def _build_chunk_records(
    entry: SourceEntry,
    source_sha256: str,
    pages: list[tuple[int, str]],
    *,
    chunk_chars: int,
    overlap_chars: int,
) -> list[_ChunkRecord]:
    records: list[_ChunkRecord] = []
    for page_number, page_text in pages:
        for piece in chunk_text(
            page_text, max_chars=chunk_chars, overlap_chars=overlap_chars
        ):
            if not tokenize(piece):
                continue
            index = len(records)
            records.append(
                _ChunkRecord(
                    id=f"{entry.id}::chunk::{index:04d}",
                    document=piece,
                    metadata={
                        "source_id": entry.id,
                        "title": entry.title,
                        "publisher": entry.publisher,
                        "url": entry.url,
                        "published": entry.published,
                        "language": entry.language,
                        "file": entry.file,
                        "format": entry.file_format,
                        "sha256": source_sha256,
                        "page": int(page_number),
                        "chunk_index": index,
                        "chunk_chars": len(piece),
                    },
                )
            )
    return records


def ingest(
    *,
    manifest_path: Path | str = DEFAULT_MANIFEST_PATH,
    chroma_path: Path | str = DEFAULT_CHROMA_PATH,
    sources_dir: Path | str | None = None,
    collection_name: str = DEFAULT_COLLECTION,
    skip_missing: bool = False,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
    embedding_model: str | None = None,
) -> IngestReport:
    """Validate, extract, embed, and rebuild the ChromaDB source collection."""

    manifest_path = Path(manifest_path)
    chroma_path = Path(chroma_path)
    if len(collection_name) < 3:
        raise ValueError("collection_name must be at least 3 characters.")
    if chunk_chars < 50:
        raise ValueError("chunk_chars must be at least 50.")
    if overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError("overlap_chars must be >= 0 and smaller than chunk_chars.")

    base_dir = (
        Path(sources_dir).resolve() if sources_dir is not None else manifest_path.resolve().parent
    )
    entries = load_manifest(manifest_path, sources_dir=base_dir)
    if not entries:
        raise IngestError(
            "No enabled sources found in the manifest. Download the official files "
            "and enable at least one entry."
        )

    reports: list[SourceReport] = []
    records: list[_ChunkRecord] = []

    for entry in entries:
        file_path = (base_dir / entry.file).resolve()
        try:
            file_path.relative_to(base_dir)
        except ValueError as exc:  # defensive; load_manifest already checks
            raise IngestError(f"Source '{entry.id}' file escapes the sources directory.") from exc

        if not file_path.is_file():
            message = f"Missing source file '{entry.file}' (download from {entry.url})."
            if skip_missing:
                reports.append(
                    SourceReport(
                        id=entry.id,
                        file=entry.file,
                        file_format=entry.file_format,
                        status="missing",
                        message=message,
                    )
                )
                continue
            raise IngestError(
                f"Source '{entry.id}': {message} Place it in {base_dir} or rerun with --skip-missing."
            )

        actual_sha = sha256_file(file_path)
        if entry.sha256 and actual_sha != entry.sha256:
            raise IngestError(
                f"Source '{entry.id}' SHA-256 mismatch for {entry.file}: "
                f"manifest has {entry.sha256}, file is {actual_sha}. "
                f"Re-download from {entry.url} or update the manifest only after verifying the file."
            )

        pages = extract_page_texts(file_path, entry.file_format)
        source_records = _build_chunk_records(
            entry,
            actual_sha,
            pages,
            chunk_chars=chunk_chars,
            overlap_chars=overlap_chars,
        )
        if not source_records:
            raise IngestError(
                f"Source '{entry.id}' ({entry.file}) produced no text chunks. "
                "If it is a scanned PDF, OCR it first or use a text-based official copy."
            )

        records.extend(source_records)
        reports.append(
            SourceReport(
                id=entry.id,
                file=entry.file,
                file_format=entry.file_format,
                status="ingested",
                pages=len(pages),
                chunks=len(source_records),
                sha256=actual_sha,
                sha256_pinned=bool(entry.sha256),
            )
        )

    if not records:
        raise IngestError(
            "No documents were ingested. Download the missing source files first "
            "or disable incomplete entries in the manifest."
        )

    # Only touch the existing index after every source has validated and chunked.
    chroma_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_path))
    existing_names = {getattr(item, "name", item) for item in client.list_collections()}
    if collection_name in existing_names:
        client.delete_collection(name=collection_name)
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    embedder = load_embedder(
        embedding_model if embedding_model is not None else "lexical"
    )
    batch_size = 100
    for offset in range(0, len(records), batch_size):
        batch = records[offset : offset + batch_size]
        collection.add(
            ids=[item.id for item in batch],
            documents=[item.document for item in batch],
            metadatas=[item.metadata for item in batch],
            embeddings=embedder.embed_many(
                [item.document for item in batch], kind="passage"
            ),
        )

    stored = collection.count()
    if stored != len(records):
        raise IngestError(
            f"ChromaDB stored {stored} chunk(s) but {len(records)} were expected."
        )

    return IngestReport(
        manifest_path=manifest_path,
        chroma_path=chroma_path,
        collection=collection_name,
        total_chunks=stored,
        sources=tuple(reports),
        embedder=embedder.name,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Ingest official first-aid sources listed in sources_manifest.yaml into "
            "a local ChromaDB collection (rebuilds the collection on every run)."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Path to the source manifest (default: {DEFAULT_MANIFEST_PATH})",
    )
    parser.add_argument(
        "--sources-dir",
        type=Path,
        default=None,
        help="Directory containing the files named in the manifest (default: manifest's directory).",
    )
    parser.add_argument(
        "--chroma-dir",
        type=Path,
        default=DEFAULT_CHROMA_PATH,
        help=f"ChromaDB persistence directory (default: {DEFAULT_CHROMA_PATH})",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
        help=f"ChromaDB collection name (default: {DEFAULT_COLLECTION})",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip enabled manifest entries whose files are not downloaded yet.",
    )
    parser.add_argument(
        "--chunk-chars",
        type=int,
        default=DEFAULT_CHUNK_CHARS,
        help=f"Maximum characters per chunk (default: {DEFAULT_CHUNK_CHARS})",
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=DEFAULT_OVERLAP_CHARS,
        help=f"Overlap between consecutive chunks (default: {DEFAULT_OVERLAP_CHARS})",
    )
    parser.add_argument(
        "--embedding-model",
        default=(os.getenv("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL),
        help=(
            "sentence-transformers model name (default: EMBEDDING_MODEL env or "
            f"{DEFAULT_EMBEDDING_MODEL}); pass 'lexical' to force the offline fallback"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        report = ingest(
            manifest_path=args.manifest,
            chroma_path=args.chroma_dir,
            sources_dir=args.sources_dir,
            collection_name=args.collection,
            skip_missing=args.skip_missing,
            chunk_chars=args.chunk_chars,
            overlap_chars=args.overlap_chars,
            embedding_model=args.embedding_model,
        )
    except (IngestError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Ingested {report.total_chunks} chunk(s) into ChromaDB collection "
        f"'{report.collection}' at {report.chroma_path} (embedder: {report.embedder})"
    )
    for source in report.sources:
        if source.status == "missing":
            print(f"  SKIP  {source.id}  ({source.file}) - {source.message}")
            continue
        pin = "pinned" if source.sha256_pinned else "NOT pinned in manifest"
        print(
            f"  OK    {source.id}  pages={source.pages} chunks={source.chunks} "
            f"sha256={source.sha256} ({pin})"
        )
        if not source.sha256_pinned:
            print(
                f"        Add this sha256 to the manifest entry '{source.id}' to pin the document."
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
