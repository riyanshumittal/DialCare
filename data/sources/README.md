# Official source documents and manifest

This folder is the **only** place the guidance engine may take medical content from.
It holds the source manifest (`sources_manifest.yaml`), the downloaded official files
(PDF / HTML / Markdown / plain text), and — after ingestion — nothing else. The local
vector index is written outside this folder to `data/chroma/` (gitignored).

`backend/ingest.py` validates and chunks the enabled documents here and builds the
ChromaDB index in `data/chroma/`. The call backend (`backend/app/retrieval.py`) reads that
index with a similarity threshold, and every grounded answer must cite the retrieved
excerpts it used (see the root `README.md` for the full pipeline and fallback rules).

## Rules

- Put **only official documents** here: national or state health programmes, WHO /
  ICMR / NHS or other recognised public-health bodies, national first-aid and
  emergency-care guidance, and official poison-control or disaster-response material.
- Every grounded answer must cite at least one source from this folder. If relevant
  excerpts are not found above the similarity threshold, the assistant escalates to
  **108 / 112** instead of answering.
- Do **not** add blog posts, social-media threads, AI-generated notes, or commercial
  pages. Conditions, first-aid steps, and "do not do this" warnings all come from
  these documents — they are never hardcoded in the backend.
- Keep the original files (PDF/HTML) and record each one's title, publisher, URL,
  publication or revision date, language, and SHA-256 hash in
  `sources_manifest.yaml`.
- Nothing in this folder is served to the browser or written to the SQLite log.
  Never copy source text into logs or API responses beyond short citations
  (title, publisher, URL, published date, language, page). Retrieved chunk text is
  used only in the server-side LLM prompt, and evidence quotes never leave the server.

## Manifest (`sources_manifest.yaml`)

```yaml
version: 1
sources:
  - id: who-bec-2018            # 2–80 chars: lowercase letters, digits, . _ -
    title: "WHO-ICRC Basic Emergency Care: approach to the acutely ill and injured"
    publisher: "World Health Organization and International Committee of the Red Cross"
    url: "https://www.who.int/publications/i/item/9789241513081"   # official only
    published: "2018"           # year/edition; use "n.d." only if truly undated
    language: en
    file: "who-bec-2018.pdf"    # path relative to this folder; no .. or absolute paths
    format: pdf                 # pdf | html | txt | md (optional; inferred from suffix)
    sha256: null                # 64-hex SHA-256 once downloaded/verified
    enabled: true               # false skips the entry
    notes: "Download the full official PDF from the WHO publication page."
```

- `url` must be `http(s)://` and official.
- `file` must stay inside this folder.
- `sha256` is `null` until you download and verify the file, then it is pinned.
- `enabled: false` keeps an entry documented without requiring its file.

### Currently listed sources

| `id` | Document | Official URL | Status |
| --- | --- | --- | --- |
| `who-bec-2018` | WHO-ICRC *Basic Emergency Care: approach to the acutely ill and injured* | <https://www.who.int/publications/i/item/9789241513081> | Enabled — download PDF |
| `who-snakebites-2016` | WHO SEARO *Guidelines for the management of snakebites*, 2nd ed. | <https://www.who.int/publications/i/item/9789290225300> | Enabled — download PDF |
| `ndma-heatwave` | NDMA *National Guidelines for Prevention and Management of Heat-Wave* | <https://ndma.gov.in/sites/default/files/PDF/Guidelines/heatwaveguidelines.pdf> | Enabled — download PDF, confirm year |
| `ircs-first-aid` | Indian Red Cross Society first-aid manual | <https://indianredcross.org/program/firstaid/> | Disabled — no direct manual PDF found (Dec 2026) |
| `erss-112` | Emergency Response Support System (112) public guidance | <https://112.gov.in/> | Disabled — site is JS-only; no ingestible text found (Dec 2026) |

All five URLs were checked as reachable in Dec 2026. The three enabled entries are the
initial corpus; add more official documents by appending manifest entries and
downloading the files. The disabled entries document gaps so nobody invents URLs.

## Ingest workflow

Run from `backend/` with the backend virtualenv:

```powershell
# 1. Download each enabled document from its official URL into data/sources/
#    using exactly the `file` name in the manifest.

# 2. First run reports each file's actual SHA-256 and builds the index.
.\.venv\Scripts\python.exe ingest.py

# 3. Copy each printed SHA-256 into the matching manifest entry, then re-run
#    (now every source is pinned; a changed/tampered file stops ingestion).
.\.venv\Scripts\python.exe ingest.py
```

On macOS / Linux use `.venv/bin/python ingest.py`.

Options:

| Flag | Default | Purpose |
| --- | --- | --- |
| `--manifest PATH` | `data/sources/sources_manifest.yaml` | Manifest to read |
| `--sources-dir PATH` | manifest's folder | Folder containing the source files |
| `--chroma-dir PATH` | `data/chroma` | ChromaDB persistence directory |
| `--collection NAME` | `firstaid_sources` | ChromaDB collection name (3+ chars) |
| `--skip-missing` | off | Skip enabled entries whose file is not downloaded yet |
| `--chunk-chars N` | `900` | Maximum characters per chunk (min 50) |
| `--overlap-chars N` | `150` | Overlap between chunks (smaller than chunk size) |

What the script does:

1. Validates the manifest (required fields, id rules, official-looking URL, relative
   file path inside this folder, supported format, 64-hex SHA-256 if pinned, enabled
   flag). Disabled entries are ignored.
2. For each enabled file: checks it exists, verifies the pinned SHA-256 if present,
   extracts text per page (`pypdf` for PDFs; an HTML parser that drops
   `script`/`style`/`noscript` for HTML; UTF-8 text for TXT/MD), and splits into
   overlapping word-boundary chunks.
3. Embeds chunks with a deterministic offline signed-hashing embedder (word, char
   trigram, and word-bigram features, 768 dimensions, Unicode-aware so Devanagari and
   other Indic scripts work). No network call and no model download are needed.
4. Rebuilds the ChromaDB collection from scratch in `data/chroma` with cosine space.
   Each chunk id is `{source_id}::chunk::{index:04d}` and its metadata records
   `source_id`, `title`, `publisher`, `url`, `published`, `language`, `file`, `format`,
   `sha256`, `page`, `chunk_index`, and `chunk_chars`.
5. Prints a per-source summary (`OK` / `SKIP`), including the actual SHA-256 and a
   reminder when an entry is not pinned yet. Exit code `1` with `error: ...` on
   failure.

Every run aborts **before touching the existing index** if a file is missing (without
`--skip-missing`), fails its SHA-256 check, cannot be parsed, or produces no text
chunks. Because a successful run rebuilds the collection, disabling or removing an
entry never leaves stale chunks behind. Re-running with unchanged sources is
idempotent.

A scanned/image-only PDF produces no extractable text and is rejected with a clear
error; find a text-based official copy or OCR it into a text/PDF source first.

## How the call backend uses the index

- `backend/app/retrieval.py` opens `RETRIEVAL_CHROMA_PATH` (default `<repo>/data/chroma`)
  lazily and queries collection `RETRIEVAL_COLLECTION` (default `firstaid_sources`).
- Queries are embedded with the same deterministic offline embedder used at ingestion
  (`backend/app/embeddings.py`), so re-ingest after changing that module.
- Only chunks with cosine similarity `>= RETRIEVAL_MIN_SCORE` (default `0.2`) are
  considered, and at most `RETRIEVAL_TOP_K` (default `4`) are sent to the grounded
  answer step.
- If the index folder is missing/empty, the collection is missing, the query fails, or
  no chunk clears the threshold, the caller gets the localized `no_source_fallback`
  message telling them to call **108 / 112**; no answer is generated from weak matches.
- A grounded answer returns only citation metadata from this index; the chunk text and
  verbatim evidence quotes stay server-side and are never returned by the API or logged.

## Adding more official sources

1. Verify the official URL and edition.
2. Add an entry to `sources_manifest.yaml` and download the file under `data/sources/`
   (or a subfolder — use a relative `file` path).
3. Run `ingest.py`, copy the printed SHA-256 into the entry, run `ingest.py` again.
4. Check the printed chunk count is sensible and review a few extracted chunks before
   relying on the index.

> Download date and exact edition matter: record them in the manifest so retrievals
> stay reproducible. Do not commit `data/chroma/` — it is a rebuildable local artifact.
