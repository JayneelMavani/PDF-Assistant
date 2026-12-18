"""Reusable Multi-PDF Retrieval-Augmented Generation (RAG) pipeline.

Pipeline stages:
1. extract_pages: Read a PDF page by page using pypdf and validate extractable text.
2. chunk_pages: Split page text into overlapping chunks storing doc_name, page, and chunk_id.
3. build_glossary / merge_glossaries: Extract abbreviations per PDF and merge them.
4. build_index: Fit one combined TF-IDF vectorizer (scikit-learn) over all chunks.
5. rewrite_query: Rewrite follow-up questions using recent chat history and selected doc names.
6. lookup_abbreviation: Answer abbreviation-meaning questions directly from the glossary.
7. retrieve: Global top-k or balanced per-document retrieval filtered by allowed_docs.
8. answer_question / ask_document: Call Gemini with doc/page citations and strict grounding.
"""

from __future__ import annotations

import io
import math
import os
import re
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Collection, Mapping, Sequence

from dotenv import find_dotenv, load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pypdf import PdfReader
from pypdf import errors as pypdf_errors
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Default chunking and retrieval settings
DEFAULT_CHUNK_SIZE = 700
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_TOP_K = 4

# Default Gemini model used when GEMINI_MODEL is not set in .env
DEFAULT_GEMINI_MODEL = "gemini-3.1-flash-lite"
DEFAULT_TIMEOUT_MS = 90_000
MAX_RETRIES = 3
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
TRANSIENT_ERROR_NAMES = {
    "RemoteProtocolError",
    "TimeoutException",
    "ConnectError",
    "ReadTimeout",
    "TransportError",
}

NOT_FOUND_REPLY = "I couldn't find this in the document."
ERROR_PREFIX = "[Error] "
LABEL_FROM_DOCUMENT = "From document"
LABEL_NOT_IN_DOCUMENT = "Not in document"
LABEL_GENERAL_KNOWLEDGE = "General knowledge (not from the PDF)"

# Connector words that may be skipped when matching initials to an abbreviation
SMALL_WORDS = {
    "of",
    "and",
    "the",
    "for",
    "in",
    "on",
    "to",
    "a",
    "an",
    "with",
    "at",
    "by",
    "from",
    "or",
    "as",
}

_NON_TERM_WORDS = {
    "this",
    "that",
    "it",
    "they",
    "there",
    "here",
    "what",
    "which",
    "who",
    "model",
    "dataset",
    "paper",
    "method",
    "approach",
    "result",
    "results",
    "score",
    "accuracy",
    *SMALL_WORDS,
}

# Patterns explicitly asking for a term/abbreviation's full form or meaning
_EXPLICIT_TERM_PATTERNS = (
    re.compile(
        r"what\s+does\s+['\"]?([A-Za-z][A-Za-z0-9\-]{1,24})['\"]?\s+(?:stand\s+for|mean)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"(?:full\s+form|long\s+form|meaning|definition|expansion)\s+of\s+['\"]?([A-Za-z][A-Za-z0-9\-]{1,24})['\"]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*['\"]?([A-Za-z][A-Za-z0-9\-]{1,24})['\"]?\s+(?:full\s+form|long\s+form|meaning|definition|expansion|stands\s+for)\s*\??\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*(?:full\s+form|expand|define)\s+['\"]?([A-Za-z][A-Za-z0-9\-]{1,24})['\"]?\s*\??\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"what(?:'s|\s+is)\s+(?:the\s+)?(?:full\s+form|long\s+form|meaning|definition|expansion)\s+of\s+['\"]?([A-Za-z][A-Za-z0-9\-]{1,24})['\"]?",
        re.IGNORECASE,
    ),
)

# Generic "what is X?" pattern — only treated as a term/abbr when X has multiple uppercase letters
_GENERIC_TERM_PATTERNS = (
    re.compile(
        r"^\s*what(?:'s|\s+is)\s+['\"]?([A-Za-z][A-Za-z0-9\-]{1,24})['\"]?\s*\??\s*$",
        re.IGNORECASE,
    ),
)

_PLACEHOLDER_KEYS = {
    "",
    "your_key_here",
    "your_gemini_api_key_here",
    "your-api-key",
}
_LOADED_ENV_MTIMES: dict[Path, int] = {}


class PDFExtractionError(Exception):
    """Friendly error raised when a PDF is empty, scanned, encrypted, or unreadable."""


@dataclass(frozen=True)
class DocumentChunk:
    """Represents one overlapping text chunk with its source document and page number."""

    chunk_index: int
    page: int
    text: str
    doc_name: str = "document.pdf"
    chunk_id: str = ""

    @property
    def page_number(self) -> int:
        """Alias for page number to support callers accessing chunk.page_number."""
        return self.page


@dataclass(frozen=True)
class RetrievedChunk:
    """Represents a retrieved chunk along with its document name, page, and cosine score."""

    chunk_index: int
    page: int
    text: str
    score: float
    doc_name: str = "document.pdf"
    chunk_id: str = ""

    @property
    def page_number(self) -> int:
        """Alias for page number."""
        return self.page


@dataclass
class TFIDFIndex:
    """Holds all document chunks alongside their combined TF-IDF vectorizer and matrix."""

    chunks: list[DocumentChunk]
    vectorizer: TfidfVectorizer
    matrix: object


@dataclass(frozen=True)
class AnswerResponse:
    """Structured QA result including display label, searched documents, and retrieved chunks."""

    answer: str
    source_label: str
    retrieved_chunks: list[RetrievedChunk]
    searched_docs: list[str]
    rewritten_query: str = ""


def _load_env() -> None:
    """Load .env variables and automatically reload if .env is edited on disk."""
    candidates: list[Path] = []
    cwd_env = find_dotenv(usecwd=True)
    if cwd_env:
        candidates.append(Path(cwd_env).resolve())
    project_env = (Path(__file__).resolve().parent / ".env").resolve()
    if project_env.is_file() and project_env not in candidates:
        candidates.append(project_env)

    for env_path in candidates:
        try:
            mtime_ns = env_path.stat().st_mtime_ns
        except OSError:
            continue
        prev = _LOADED_ENV_MTIMES.get(env_path)
        if prev is None:
            load_dotenv(dotenv_path=env_path, override=False)
            _LOADED_ENV_MTIMES[env_path] = mtime_ns
        elif mtime_ns != prev:
            load_dotenv(dotenv_path=env_path, override=True)
            _LOADED_ENV_MTIMES[env_path] = mtime_ns


def get_gemini_model() -> str:
    """Return the Gemini model name from GEMINI_MODEL in .env (or the default)."""
    _load_env()
    model = (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
    return model or DEFAULT_GEMINI_MODEL


def has_valid_api_key() -> bool:
    """Check whether GEMINI_API_KEY is configured without exposing its value."""
    _load_env()
    key = (os.getenv("GEMINI_API_KEY") or "").strip()
    return key.lower() not in _PLACEHOLDER_KEYS


def is_error_message(text: str) -> bool:
    """Return True when answer_question returned a friendly error message."""
    return text.startswith(ERROR_PREFIX)


def _read_pdf_bytes(pdf_file: bytes | BinaryIO | str | Path) -> bytes:
    """Normalize a file path, file-like upload, or raw bytes into bytes."""
    if isinstance(pdf_file, bytes):
        return pdf_file
    if isinstance(pdf_file, (str, Path)):
        path = Path(pdf_file)
        if not path.is_file():
            raise PDFExtractionError(f"PDF file not found: {path}")
        return path.read_bytes()
    if hasattr(pdf_file, "seek"):
        pdf_file.seek(0)
    data = pdf_file.read()
    return data.encode("utf-8") if isinstance(data, str) else bytes(data)


def _clean_page_text(text: str) -> str:
    """Normalize line endings and extra spaces while preserving paragraph breaks."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t\f\v]+", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_pages(pdf_file: bytes | BinaryIO | str | Path) -> list[tuple[int, str]]:
    """Extract text page by page from a PDF using pypdf."""
    raw_bytes = _read_pdf_bytes(pdf_file)
    if not raw_bytes:
        raise PDFExtractionError(
            "The PDF file is empty. Please choose a valid PDF with selectable text."
        )

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
    except pypdf_errors.EmptyFileError as exc:
        raise PDFExtractionError("The PDF file is empty.") from exc
    except (pypdf_errors.PyPdfError, Exception) as exc:
        raise PDFExtractionError(f"Could not read this PDF file: {exc}") from exc

    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception as exc:
            raise PDFExtractionError(
                "This PDF is password-protected and cannot be opened."
            ) from exc
        if decrypted == 0:
            raise PDFExtractionError(
                "This PDF is password-protected and cannot be opened."
            )

    if len(reader.pages) == 0:
        raise PDFExtractionError("This PDF has 0 pages.")

    pages: list[tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except (pypdf_errors.PyPdfError, Exception) as exc:
            raise PDFExtractionError(
                f"Failed to extract text from page {page_num}: {exc}"
            ) from exc
        cleaned = _clean_page_text(raw_text)
        if cleaned:
            pages.append((page_num, cleaned))

    total_non_ws = sum(len(re.sub(r"\s+", "", text)) for _, text in pages)
    if not pages or total_non_ws == 0:
        raise PDFExtractionError(
            "No extractable text was found in this PDF. It appears to be empty or a "
            "scanned image-only PDF (OCR is needed before querying)."
        )

    return pages


def _is_mostly_uppercase_abbr(token: str) -> bool:
    """Return True for tokens of 2-8 letters that are mostly uppercase (e.g. NER, BiLSTM)."""
    if not token.isalpha() or not (2 <= len(token) <= 8):
        return False
    upper_count = sum(1 for ch in token if ch.isupper())
    return upper_count > len(token) / 2


def _matches_initial_sequence(
    initial_pairs: Sequence[tuple[str, bool]], abbr_lower: str
) -> bool:
    """Check whether word initials match abbr_lower (allowing SMALL_WORDS to be skipped)."""

    def _dfs(seq_idx: int, abbr_idx: int) -> bool:
        if seq_idx == len(initial_pairs):
            return abbr_idx == len(abbr_lower)
        ch, is_small = initial_pairs[seq_idx]
        if abbr_idx < len(abbr_lower) and ch == abbr_lower[abbr_idx]:
            if _dfs(seq_idx + 1, abbr_idx + 1):
                return True
        if is_small:
            return _dfs(seq_idx + 1, abbr_idx)
        return False

    return _dfs(0, 0)


def _span_matches_abbreviation(words: Sequence[str], abbr: str) -> bool:
    """Return True if the candidate word span's initials match the letters of abbr."""
    cleaned = [w.strip(".,;:\"'`()[]{}") for w in words]
    cleaned = [w for w in cleaned if w]
    if not cleaned:
        return False

    if any(any(ch.isdigit() for ch in w) for w in cleaned):
        return False
    if cleaned[0].lower() in SMALL_WORDS or cleaned[-1].lower() in SMALL_WORDS:
        return False

    space_seq = [(w[0].lower(), w.lower() in SMALL_WORDS) for w in cleaned]
    if _matches_initial_sequence(space_seq, abbr.lower()):
        return True

    sub_words = [part for w in cleaned for part in w.split("-") if part]
    if len(sub_words) != len(cleaned):
        hyphen_seq = [(sw[0].lower(), sw.lower() in SMALL_WORDS) for sw in sub_words]
        if _matches_initial_sequence(hyphen_seq, abbr.lower()):
            return True

    return False


def build_glossary(
    pages: Sequence[tuple[int, str]], doc_name: str = "document.pdf"
) -> dict[str, dict[str, Any]]:
    """Scan all pages of a single document for abbreviation definitions.

    Returns {ABBR: {"full_form": ..., "page": ..., "doc_name": doc_name}}.
    """
    glossary: dict[str, dict[str, Any]] = {}

    for page_num, page_text in pages:
        dehyphenated = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", page_text)
        normalized = unicodedata.normalize("NFKC", re.sub(r"\s+", " ", dehyphenated)).strip()
        if not normalized:
            continue

        for match in re.finditer(r"\(([^()]{2,120})\)", normalized):
            inside = match.group(1).strip()
            before_text = normalized[: match.start()]

            # Pattern (a): Full Form (ABBR)
            if _is_mostly_uppercase_abbr(inside):
                if inside in glossary:
                    continue
                clause = re.split(r"[.!?;:,\(\)]+", before_text)[-1].strip()
                tokens = clause.split()[-12:]
                for length in range(1, len(tokens) + 1):
                    candidate = tokens[-length:]
                    if _span_matches_abbreviation(candidate, inside):
                        full_form = " ".join(w.strip(".,;:\"'") for w in candidate)
                        glossary[inside] = {
                            "full_form": full_form,
                            "page": page_num,
                            "doc_name": doc_name,
                        }
                        break
                continue

            # Pattern (b): ABBR (full form)
            abbr_match = re.search(r"(?<![A-Za-z0-9])([A-Za-z]{2,8})\s*$", before_text)
            if abbr_match:
                abbr = abbr_match.group(1)
                if not _is_mostly_uppercase_abbr(abbr) or abbr in glossary:
                    continue
                if re.search(r"\b\d{4}\b|et\s+al\.", inside, re.IGNORECASE):
                    continue
                first_clause = re.split(r"[.;:]", inside)[0].strip()
                inner_tokens = first_clause.split()[:12]
                for length in range(1, len(inner_tokens) + 1):
                    candidate = inner_tokens[:length]
                    if _span_matches_abbreviation(candidate, abbr):
                        full_form = " ".join(w.strip(".;:\"'") for w in candidate).rstrip(
                            ","
                        )
                        glossary[abbr] = {
                            "full_form": full_form,
                            "page": page_num,
                            "doc_name": doc_name,
                        }
                        break

    return glossary


def merge_glossaries(
    doc_glossaries: Sequence[tuple[str, Mapping[str, Mapping[str, Any]]]]
) -> dict[str, list[dict[str, Any]]]:
    """Merge per-document glossaries into {ABBR: [{"full_form", "doc_name", "page"}, ...]}.

    If multiple documents define the same abbreviation, all definitions are preserved.
    """
    merged: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for doc_name, glossary in doc_glossaries:
        for abbr, info in glossary.items():
            merged[abbr].append(
                {
                    "full_form": info["full_form"],
                    "doc_name": info.get("doc_name", doc_name),
                    "page": info["page"],
                }
            )
    return dict(merged)


def _normalize_glossary_entries(
    raw_value: Mapping[str, Any] | Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Normalize either single-doc dict or merged list entries into a list of dicts."""
    if isinstance(raw_value, Mapping):
        return [
            {
                "full_form": raw_value["full_form"],
                "doc_name": raw_value.get("doc_name", "document.pdf"),
                "page": raw_value["page"],
            }
        ]
    return [dict(item) for item in raw_value]


def _looks_like_named_term(token: str) -> bool:
    """Return True if token looks like an acronym or named technical term (e.g. NER, CoVoST)."""
    if token.lower() in _NON_TERM_WORDS:
        return False
    upper_count = sum(1 for ch in token if ch.isupper())
    return upper_count >= 2 or (upper_count >= 1 and any(ch.isdigit() for ch in token))


def extract_abbreviation_target(question: str) -> str | None:
    """Return the queried term/abbreviation if the question asks for its full form or meaning."""
    cleaned = question.strip()
    if not cleaned:
        return None

    for pattern in _EXPLICIT_TERM_PATTERNS:
        match = pattern.search(cleaned)
        if match:
            candidate = match.group(1).strip(".,;:\"'?!")
            if candidate and candidate.lower() not in _NON_TERM_WORDS:
                return candidate

    for pattern in _GENERIC_TERM_PATTERNS:
        match = pattern.search(cleaned)
        if match:
            candidate = match.group(1).strip(".,;:\"'?!")
            if _looks_like_named_term(candidate):
                return candidate

    return None


def _glossary_contains_term(
    term: str,
    glossary: Mapping[str, Any] | None,
    allowed_docs: Collection[str] | None = None,
) -> bool:
    """Return True if `term` has at least one active glossary entry."""
    if not glossary:
        return False
    allowed_set = set(allowed_docs) if allowed_docs is not None else None
    for abbr, raw_val in glossary.items():
        if abbr.lower() != term.lower():
            continue
        entries = _normalize_glossary_entries(raw_val)
        if allowed_set is not None:
            entries = [e for e in entries if e["doc_name"] in allowed_set]
        if entries:
            return True
    return False


def lookup_abbreviation(
    question: str,
    glossary: Mapping[str, Any],
    *,
    allowed_docs: Collection[str] | None = None,
) -> dict[str, Any] | None:
    """Look up an abbreviation's full form in single-doc or merged glossaries.

    When multiple documents define the same abbreviation differently, all matching
    definitions are returned as: "In <doc A>: ..., in <doc B>: ...".
    """
    if not glossary or not question.strip():
        return None

    allowed_set = set(allowed_docs) if allowed_docs is not None else None
    glossary_ci = {abbr.lower(): (abbr, val) for abbr, val in glossary.items()}
    cleaned = question.strip()

    for pattern in (*_EXPLICIT_TERM_PATTERNS, *_GENERIC_TERM_PATTERNS):
        match = pattern.search(cleaned)
        if match:
            candidate = match.group(1).strip(".,;:\"'?!")
            found = glossary_ci.get(candidate.lower())
            if found:
                abbr, raw_val = found
                entries = _normalize_glossary_entries(raw_val)
                if allowed_set is not None:
                    entries = [e for e in entries if e["doc_name"] in allowed_set]
                if not entries:
                    return None

                if len(entries) == 1:
                    entry = entries[0]
                    doc_part = (
                        f"{entry['doc_name']}, p.{entry['page']}"
                        if "doc_name" in entry and entry["doc_name"] != "document.pdf"
                        else f"defined on page {entry['page']}"
                    )
                    answer = f"{abbr} stands for {entry['full_form']} ({doc_part})."
                else:
                    distinct_forms = {e["full_form"].strip().lower() for e in entries}
                    if len(distinct_forms) == 1:
                        citations = ", ".join(
                            f"{e['doc_name']} p.{e['page']}" for e in entries
                        )
                        answer = f"{abbr} stands for {entries[0]['full_form']} ({citations})."
                    else:
                        parts = [
                            f"In {e['doc_name']} (p.{e['page']}): {e['full_form']}"
                            for e in entries
                        ]
                        answer = f"{abbr} — " + "; ".join(parts) + "."

                return {
                    "abbreviation": abbr,
                    "entries": entries,
                    "full_form": entries[0]["full_form"],
                    "page": entries[0]["page"],
                    "answer": answer,
                    "source_type": "document",
                }
            if candidate.lower() not in _NON_TERM_WORDS:
                return None

    return None


def _snap_end_to_boundary(text: str, start: int, target_end: int, size: int) -> int:
    """Move chunk end slightly backward to a sentence or word boundary if nearby."""
    search_floor = max(start + size // 2, target_end - 150)
    for sep, keep in (("\n\n", 0), ("\n", 0), (". ", 1), ("? ", 1), ("! ", 1), (" ", 0)):
        pos = text.rfind(sep, search_floor, target_end)
        if pos != -1 and pos + keep > start:
            return pos + keep
    return target_end


def _align_overlap_start(text: str, start: int, raw_next: int, end: int) -> int:
    """Avoid starting the next overlapping chunk in the middle of a word."""
    if raw_next <= 0 or raw_next >= end:
        return raw_next
    if not text[raw_next - 1].isspace() and not text[raw_next].isspace():
        limit = min(end, raw_next + 30)
        for idx in range(raw_next, limit):
            if text[idx].isspace():
                while idx < end and text[idx].isspace():
                    idx += 1
                if start < idx < end:
                    return idx
                break
    return raw_next


def chunk_pages(
    pages: Sequence[tuple[int, str]],
    size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    doc_name: str = "document.pdf",
) -> list[DocumentChunk]:
    """Split extracted (page_number, text) pairs into overlapping chunks with unique IDs."""
    if size <= 0:
        raise ValueError("Chunk size must be positive.")
    if overlap < 0 or overlap >= size:
        raise ValueError("Chunk overlap must be >= 0 and smaller than chunk size.")

    chunks: list[DocumentChunk] = []
    chunk_idx = 1

    for page_num, page_text in pages:
        text = page_text.strip()
        if not text:
            continue

        if len(text) <= size:
            chunks.append(
                DocumentChunk(
                    chunk_index=chunk_idx,
                    page=page_num,
                    text=text,
                    doc_name=doc_name,
                    chunk_id=f"{doc_name}::p{page_num}::c{chunk_idx}",
                )
            )
            chunk_idx += 1
            continue

        start = 0
        text_len = len(text)
        while start < text_len:
            target_end = min(start + size, text_len)
            end = (
                _snap_end_to_boundary(text, start, target_end, size)
                if target_end < text_len
                else text_len
            )
            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    DocumentChunk(
                        chunk_index=chunk_idx,
                        page=page_num,
                        text=piece,
                        doc_name=doc_name,
                        chunk_id=f"{doc_name}::p{page_num}::c{chunk_idx}",
                    )
                )
                chunk_idx += 1

            if end >= text_len:
                break

            raw_next = max(start + 1, end - overlap)
            start = _align_overlap_start(text, start, raw_next, end)

    return chunks


def build_index(chunks: Sequence[DocumentChunk]) -> TFIDFIndex:
    """Build one combined TF-IDF search index across all loaded documents' chunks."""
    if not chunks:
        raise PDFExtractionError("Cannot build search index from empty documents.")

    chunk_list = list(chunks)
    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2),
        lowercase=True,
    )
    try:
        matrix = vectorizer.fit_transform([chunk.text for chunk in chunk_list])
    except ValueError as exc:
        raise PDFExtractionError(
            "These PDFs do not contain enough searchable words (they may be scanned or empty)."
        ) from exc

    return TFIDFIndex(chunks=chunk_list, vectorizer=vectorizer, matrix=matrix)


def retrieve(
    question: str,
    index: TFIDFIndex,
    k: int = DEFAULT_TOP_K,
    allowed_docs: Collection[str] | None = None,
    *,
    balanced: bool = False,
) -> list[RetrievedChunk]:
    """Retrieve top-k chunks by cosine similarity, restricted to `allowed_docs`.

    When `balanced=True`, retrieves top ceil(k / num_selected_docs) chunks from EACH
    selected document so comparison questions receive context from every paper.
    """
    cleaned_question = question.strip()
    if not cleaned_question or not index.chunks:
        return []

    allowed_set = set(allowed_docs) if allowed_docs is not None else None
    eligible_indices = [
        idx
        for idx, chunk in enumerate(index.chunks)
        if allowed_set is None or chunk.doc_name in allowed_set
    ]
    if not eligible_indices:
        return []

    query_vector = index.vectorizer.transform([cleaned_question])
    all_scores = cosine_similarity(query_vector, index.matrix).flatten().tolist()

    if not balanced:
        top_k = max(1, min(k, len(eligible_indices)))
        ranked = sorted(eligible_indices, key=all_scores.__getitem__, reverse=True)[:top_k]
    else:
        by_doc: dict[str, list[int]] = defaultdict(list)
        for idx in eligible_indices:
            by_doc[index.chunks[idx].doc_name].append(idx)

        per_doc_k = max(1, math.ceil(k / len(by_doc)))
        selected: list[int] = []
        for doc_indices in by_doc.values():
            top_for_doc = sorted(doc_indices, key=all_scores.__getitem__, reverse=True)[
                :per_doc_k
            ]
            selected.extend(top_for_doc)
        ranked = sorted(selected, key=all_scores.__getitem__, reverse=True)

    return [
        RetrievedChunk(
            chunk_index=index.chunks[idx].chunk_index,
            page=index.chunks[idx].page,
            text=index.chunks[idx].text,
            score=float(all_scores[idx]),
            doc_name=index.chunks[idx].doc_name,
            chunk_id=index.chunks[idx].chunk_id,
        )
        for idx in ranked
    ]


def _relevant_glossary_entries(
    question: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    glossary: Mapping[str, Any] | None,
    allowed_docs: Collection[str] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """Return glossary entries whose abbreviation appears in the question or retrieved chunks."""
    if not glossary:
        return []
    allowed_set = set(allowed_docs) if allowed_docs is not None else None
    combined_text = question + "\n" + "\n".join(c.text for c in retrieved_chunks)
    matched: list[tuple[str, dict[str, Any]]] = []
    for abbr, raw_val in glossary.items():
        if not re.search(rf"(?<![A-Za-z0-9]){re.escape(abbr)}(?![A-Za-z0-9])", combined_text):
            continue
        for entry in _normalize_glossary_entries(raw_val):
            if allowed_set is None or entry["doc_name"] in allowed_set:
                matched.append((abbr, entry))
    return matched


def _format_context_blocks(retrieved_chunks: Sequence[RetrievedChunk]) -> str:
    """Format retrieved chunks labeled with [doc_name, p.X] for multi-document grounding."""
    if not retrieved_chunks:
        return "(No relevant context was retrieved from the selected documents.)"
    return "\n\n---\n\n".join(
        f"[{chunk.doc_name}, p.{chunk.page}]\n{chunk.text}" for chunk in retrieved_chunks
    )


def build_prompt(
    question: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    glossary: Mapping[str, Any] | None = None,
    allowed_docs: Collection[str] | None = None,
) -> str:
    """Format retrieved chunks, relevant abbreviations, and multi-doc citation rules."""
    context_text = _format_context_blocks(retrieved_chunks)
    relevant_abbrs = _relevant_glossary_entries(
        question, retrieved_chunks, glossary, allowed_docs=allowed_docs
    )
    glossary_section = ""
    if relevant_abbrs:
        lines = [
            f"- {abbr}: {entry['full_form']} ({entry['doc_name']}, p.{entry['page']})"
            for abbr, entry in relevant_abbrs
        ]
        glossary_section = "Abbreviations in this document:\n" + "\n".join(lines) + "\n\n"

    return (
        "You are a helpful PDF Question Answering Assistant.\n"
        "Answer the question ONLY from the provided context below.\n"
        "Keep the answer concise and factual.\n"
        "Rules for multi-document citations:\n"
        "- Cite the source document and page number for each claim, e.g. (1908.05828.pdf, p.3).\n"
        "- Never mix up or merge facts from different documents.\n"
        "- When more than one document is used, state clearly which document each part of the answer comes from.\n"
        "If none of the selected documents contains the answer, keep your reply to at most "
        "two sentences using ONLY the provided context:\n"
        f'1. Keep the first sentence exact: "{NOT_FOUND_REPLY}"\n'
        "2. Add one short second sentence explaining what the retrieved context is "
        "actually about, or gently correcting the question's premise if it seems mistaken "
        "(omit this second sentence if no context was retrieved).\n\n"
        f"{glossary_section}"
        f"Context:\n{context_text}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer:"
    )


def build_term_lookup_prompt(
    question: str,
    term: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    glossary: Mapping[str, Any] | None = None,
    allow_general: bool = False,
    allowed_docs: Collection[str] | None = None,
) -> str:
    """Build a prompt for name/abbreviation questions not resolved by the glossary."""
    context_text = _format_context_blocks(retrieved_chunks)
    relevant_abbrs = _relevant_glossary_entries(
        question, retrieved_chunks, glossary, allowed_docs=allowed_docs
    )
    glossary_section = ""
    if relevant_abbrs:
        lines = [
            f"- {abbr}: {entry['full_form']} ({entry['doc_name']}, p.{entry['page']})"
            for abbr, entry in relevant_abbrs
        ]
        glossary_section = "Abbreviations in this document:\n" + "\n".join(lines) + "\n\n"

    general_instruction = (
        f'\n  3. On a new line after that, add:\n'
        f'     "{LABEL_GENERAL_KNOWLEDGE}: <concise full form/meaning from general knowledge; state clearly if you are inferring it>"'
        if allow_general
        else "\n  Do NOT add any outside or general knowledge."
    )

    return (
        "You are a helpful PDF Question Answering Assistant.\n"
        f"The user is asking for the full form or meaning of '{term}'.\n"
        "Check ONLY the provided context first:\n"
        f"- If the provided context explicitly spells out what '{term}' stands for, "
        "answer concisely using ONLY the provided context and cite (doc_name, p.X).\n"
        f"- If the provided context does NOT explicitly spell out what '{term}' stands for, "
        "format your reply like this:\n"
        f'  1. Start with EXACTLY: "{NOT_FOUND_REPLY} The document never spells out \'{term}\'."\n'
        f"  2. Immediately follow with ONE short sentence (drawn ONLY from the provided context) "
        f"describing how the document characterizes '{term}' (cite doc_name and page if mentioned, "
        f"or state that the retrieved passages do not describe '{term}')."
        f"{general_instruction}\n\n"
        f"{glossary_section}"
        f"Context:\n{context_text}\n\n"
        f"Question: {question.strip()}\n\n"
        "Answer:"
    )


def _is_retryable_exception(exc: Exception) -> bool:
    """Identify rate-limit (429), transient server errors, and dropped connections."""
    if isinstance(exc, genai_errors.APIError):
        return exc.code in RETRYABLE_STATUS_CODES
    if isinstance(exc, ConnectionError):
        return True
    return exc.__class__.__name__ in TRANSIENT_ERROR_NAMES


def _invoke_gemini(prompt: str, *, client: genai.Client | None = None) -> str:
    """Send a prompt to Gemini with retry/backoff and friendly error handling."""
    _load_env()
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if client is None and api_key.lower() in _PLACEHOLDER_KEYS:
        return (
            f"{ERROR_PREFIX}GEMINI_API_KEY is missing. Please add your key to the .env file."
        )

    model_name = get_gemini_model()

    def _call_with_retries(active_client: genai.Client) -> str:
        last_error: Exception | None = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = active_client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.1),
                )
                answer = (response.text or "").strip()
                return answer or NOT_FOUND_REPLY
            except Exception as exc:
                last_error = exc
                if attempt < MAX_RETRIES and _is_retryable_exception(exc):
                    time.sleep(1.5 * (2**attempt))
                    continue
                break

        if isinstance(last_error, genai_errors.APIError):
            if last_error.code == 429:
                return (
                    f"{ERROR_PREFIX}Rate limit reached for Gemini model '{model_name}'. "
                    "Please wait a few seconds and try again."
                )
            return (
                f"{ERROR_PREFIX}Gemini API returned an error ({last_error.code}): "
                f"{last_error.message or last_error}"
            )
        return f"{ERROR_PREFIX}Could not reach Gemini API: {last_error}"

    if client is not None:
        return _call_with_retries(client)

    with genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=DEFAULT_TIMEOUT_MS, retry_options=None),
    ) as managed_client:
        return _call_with_retries(managed_client)


def rewrite_query(
    question: str,
    chat_history: Sequence[Mapping[str, Any]] | None,
    selected_docs: Sequence[str] | None = None,
    *,
    client: genai.Client | None = None,
) -> str:
    """Rewrite a follow-up question into a standalone query using chat history and doc names."""
    cleaned = question.strip()
    if not cleaned or not chat_history:
        return cleaned

    recent_turns = [
        f"{m.get('role', 'user').capitalize()}: {str(m.get('content', '')).strip()}"
        for m in chat_history[-6:]
        if m.get("content") and not m.get("is_error")
    ]
    if not recent_turns:
        return cleaned

    docs_line = (
        "Selected documents: " + ", ".join(selected_docs) + "\n"
        if selected_docs
        else ""
    )
    prompt = (
        "Rewrite the follow-up question into a clear standalone search query for document retrieval.\n"
        "Resolve pronouns or references like 'both papers', 'it', 'they', or 'the second paper' "
        "using the conversation history and selected document names.\n"
        "Return ONLY the rewritten question (keep it concise, do not answer it).\n\n"
        f"{docs_line}"
        "Recent conversation:\n" + "\n".join(recent_turns) + "\n\n"
        f"Follow-up question: {cleaned}\n\n"
        "Standalone query:"
    )
    rewritten = _invoke_gemini(prompt, client=client)
    if is_error_message(rewritten) or not rewritten.strip():
        return cleaned
    return rewritten.strip().strip('"')


def _classify_source_label(answer: str) -> str:
    """Assign 'Not in document' whenever the answer starts with NOT_FOUND_REPLY."""
    if answer.lstrip().startswith(NOT_FOUND_REPLY):
        return LABEL_NOT_IN_DOCUMENT
    return LABEL_FROM_DOCUMENT


def answer_question(
    question: str,
    retrieved_chunks: Sequence[RetrievedChunk],
    *,
    glossary: Mapping[str, Any] | None = None,
    allow_general: bool = False,
    allowed_docs: Collection[str] | None = None,
    client: genai.Client | None = None,
) -> str:
    """Answer a question using retrieved chunks and optional glossary/general fallback."""
    if glossary:
        hit = lookup_abbreviation(question, glossary, allowed_docs=allowed_docs)
        if hit is not None:
            return hit["answer"]

    target_term = extract_abbreviation_target(question)
    if target_term is not None and not _glossary_contains_term(
        target_term, glossary, allowed_docs=allowed_docs
    ):
        prompt = build_term_lookup_prompt(
            question,
            target_term,
            retrieved_chunks,
            glossary=glossary,
            allow_general=allow_general,
            allowed_docs=allowed_docs,
        )
        return _invoke_gemini(prompt, client=client)

    prompt = build_prompt(
        question, retrieved_chunks, glossary=glossary, allowed_docs=allowed_docs
    )
    return _invoke_gemini(prompt, client=client)


def ask_document(
    question: str,
    index: TFIDFIndex,
    *,
    glossary: Mapping[str, Any] | None = None,
    k: int = DEFAULT_TOP_K,
    allowed_docs: Collection[str] | None = None,
    balanced: bool = False,
    allow_general: bool = False,
    chat_history: Sequence[Mapping[str, Any]] | None = None,
    client: genai.Client | None = None,
) -> AnswerResponse:
    """Run the full answering flow across one or more selected documents."""
    if allowed_docs is not None:
        allowed_set = set(allowed_docs)
        searched_docs = [
            doc
            for doc in dict.fromkeys(c.doc_name for c in index.chunks)
            if doc in allowed_set
        ]
    else:
        searched_docs = list(dict.fromkeys(c.doc_name for c in index.chunks))

    if not searched_docs:
        return AnswerResponse(
            answer=f"{NOT_FOUND_REPLY} No documents are currently selected for search.",
            source_label=LABEL_NOT_IN_DOCUMENT,
            retrieved_chunks=[],
            searched_docs=[],
        )

    # Step 1: Check merged document abbreviation glossary BEFORE retrieval and LLM
    if glossary:
        hit = lookup_abbreviation(question, glossary, allowed_docs=searched_docs)
        if hit is not None:
            return AnswerResponse(
                answer=hit["answer"],
                source_label=LABEL_FROM_DOCUMENT,
                retrieved_chunks=[],
                searched_docs=searched_docs,
            )

    # Step 2: Optional follow-up query rewriting including selected document names
    effective_query = (
        rewrite_query(question, chat_history, searched_docs, client=client)
        if chat_history
        else question.strip()
    )
    if effective_query != question.strip() and glossary:
        hit_rewritten = lookup_abbreviation(
            effective_query, glossary, allowed_docs=searched_docs
        )
        if hit_rewritten is not None:
            return AnswerResponse(
                answer=hit_rewritten["answer"],
                source_label=LABEL_FROM_DOCUMENT,
                retrieved_chunks=[],
                searched_docs=searched_docs,
                rewritten_query=effective_query,
            )

    # Step 3: Retrieve chunks (global top-k or balanced per-document) from allowed_docs only
    retrieved_chunks = retrieve(
        effective_query,
        index,
        k=k,
        allowed_docs=searched_docs,
        balanced=balanced,
    )

    target_term = extract_abbreviation_target(effective_query) or extract_abbreviation_target(
        question
    )
    if target_term is not None and not _glossary_contains_term(
        target_term, glossary, allowed_docs=searched_docs
    ):
        prompt = build_term_lookup_prompt(
            effective_query,
            target_term,
            retrieved_chunks,
            glossary=glossary,
            allow_general=allow_general,
            allowed_docs=searched_docs,
        )
    else:
        prompt = build_prompt(
            effective_query,
            retrieved_chunks,
            glossary=glossary,
            allowed_docs=searched_docs,
        )

    answer = _invoke_gemini(prompt, client=client)
    source_label = _classify_source_label(answer)
    return AnswerResponse(
        answer=answer,
        source_label=source_label,
        retrieved_chunks=retrieved_chunks,
        searched_docs=searched_docs,
        rewritten_query=effective_query if effective_query != question.strip() else "",
    )
