"""Streamlit web app for the Multi-PDF Question Answering Assistant."""

from __future__ import annotations

import csv
import hashlib
import html
from collections import defaultdict
from pathlib import Path
from typing import Any

import streamlit as st

from rag import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    ERROR_PREFIX,
    LABEL_GENERAL_KNOWLEDGE,
    LABEL_NOT_IN_DOCUMENT,
    NOT_FOUND_REPLY,
    DocumentChunk,
    PDFExtractionError,
    TFIDFIndex,
    ask_document,
    build_glossary,
    build_index,
    chunk_pages,
    extract_pages,
    get_gemini_model,
    has_valid_api_key,
    is_error_message,
    merge_glossaries,
)
from styles import load_css

PAPERS_DIR = Path(__file__).resolve().parent / "papers"
RESULTS_CSV = Path(__file__).resolve().parent / "results.csv"

MAX_FILES = 10
MAX_FILE_SIZE_MB = 30
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

st.set_page_config(
    page_title="PDF Question Answering Assistant",
    page_icon="📄",
    layout="centered",
)


@st.cache_data(show_spinner=False)
def _process_single_pdf(
    pdf_bytes: bytes, md5_hash: str, doc_name: str
) -> tuple[int, list[DocumentChunk], dict[str, dict[str, Any]]]:
    """Extract pages, chunk text, and extract abbreviations for one PDF (cached by MD5+name)."""
    _ = md5_hash
    pages = extract_pages(pdf_bytes)
    chunks = chunk_pages(
        pages,
        size=DEFAULT_CHUNK_SIZE,
        overlap=DEFAULT_CHUNK_OVERLAP,
        doc_name=doc_name,
    )
    glossary = build_glossary(pages, doc_name=doc_name)
    return len(pages), chunks, glossary


@st.cache_resource(show_spinner=False)
def _get_combined_index_and_glossary(
    docs_signature: tuple[tuple[str, str], ...],
    _all_chunks: list[DocumentChunk],
    _per_doc_glossaries: list[tuple[str, dict[str, dict[str, Any]]]],
) -> tuple[TFIDFIndex, dict[str, list[dict[str, Any]]]]:
    """Build and cache ONE combined TF-IDF index and merged glossary across loaded PDFs."""
    _ = docs_signature
    index = build_index(_all_chunks)
    merged_glossary = merge_glossaries(_per_doc_glossaries)
    return index, merged_glossary


def _list_local_papers() -> list[Path]:
    """Return sorted PDF paths found inside the local papers/ directory."""
    if not PAPERS_DIR.is_dir():
        return []
    return sorted(PAPERS_DIR.glob("*.pdf"))


def _init_session_state(paper_names: list[str]) -> None:
    """Initialize chat history, document selection, and uploader state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None
    if "uploader_key" not in st.session_state:
        st.session_state.uploader_key = 0
    if "papers_multiselect" not in st.session_state:
        st.session_state.papers_multiselect = [paper_names[0]] if paper_names else []


def _set_all_docs_included(doc_hashes: list[str], included: bool) -> None:
    """Select or deselect all loaded documents for search (before widgets render)."""
    for md5_hash in doc_hashes:
        st.session_state[f"include_doc_{md5_hash}"] = included


def _clear_chat_history() -> None:
    """Clear only chat history while keeping all loaded documents intact."""
    st.session_state.messages = []
    st.session_state.pending_question = None


def _remove_all_documents() -> None:
    """Unload all picked and uploaded PDFs (executed via on_click before widget init)."""
    st.session_state.papers_multiselect = []
    st.session_state.uploader_key += 1
    for key in list(st.session_state.keys()):
        if key.startswith("include_doc_"):
            del st.session_state[key]


def _render_header(comic_theme: bool) -> None:
    """Render the comic-book header (or standard Streamlit title when theme is off)."""
    if not comic_theme:
        st.title("PDF Question Answering Assistant")
        st.write(
            "Pick papers from `papers/` and/or upload PDFs in the sidebar, then ask "
            "questions grounded strictly in the selected documents."
        )
        return

    st.markdown(
        """
        <div class="comic-header">
            <span class="comic-doodle comic-doodle--tl">✦</span>
            <span class="comic-doodle comic-doodle--tr">★</span>
            <span class="comic-doodle comic-doodle--br">⚡</span>
            <h1 class="comic-title">PDF Question Answering Assistant</h1>
            <svg class="comic-squiggle" viewBox="0 0 360 14" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
                <path d="M2 8 Q 22 2, 42 8 T 82 8 T 122 8 T 162 8 T 202 8 T 242 8 T 282 8 T 322 8 T 358 7"
                      stroke="#1A1A1A" stroke-width="4" stroke-linecap="round"/>
            </svg>
            <p class="comic-subtitle">
                Pick papers from <code>papers/</code> and/or upload PDFs in the sidebar, then ask questions grounded strictly in the selected documents.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_source_label(label: str, answer_text: str, comic_theme: bool) -> None:
    """Render 'From document', grey 'Not in document', or 'General knowledge' stickers."""
    is_not_found = (
        label == LABEL_NOT_IN_DOCUMENT
        or answer_text.lstrip().startswith(NOT_FOUND_REPLY)
    )
    has_general_line = f"{LABEL_GENERAL_KNOWLEDGE}:" in answer_text

    labels_to_show: list[tuple[str, str]] = []
    if is_not_found:
        labels_to_show.append((LABEL_NOT_IN_DOCUMENT, "comic-sticker--notfound"))
        if has_general_line:
            labels_to_show.append((LABEL_GENERAL_KNOWLEDGE, "comic-sticker--general"))
    elif label == LABEL_GENERAL_KNOWLEDGE:
        labels_to_show.append((LABEL_GENERAL_KNOWLEDGE, "comic-sticker--general"))
    elif label:
        labels_to_show.append((label, "comic-sticker--doc"))

    if not labels_to_show:
        return

    if not comic_theme:
        st.caption(" | ".join(text for text, _ in labels_to_show))
        return

    badges_html = " ".join(
        f'<span class="comic-sticker {css_cls}">{html.escape(text)}</span>'
        for text, css_cls in labels_to_show
    )
    st.markdown(badges_html, unsafe_allow_html=True)


def _render_sources(sources: list[dict[str, Any]], *, not_found: bool = False) -> None:
    """Render retrieved chunks grouped by document inside Sources / Closest passages searched."""
    if not sources:
        return
    expander_title = "Closest passages searched" if not_found else "Sources"

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for src in sources:
        grouped[src.get("doc_name", "document.pdf")].append(src)

    with st.expander(expander_title):
        doc_items = list(grouped.items())
        for doc_idx, (doc_name, doc_chunks) in enumerate(doc_items):
            st.markdown(f"#### 📄 {doc_name}")
            for chunk_idx, src in enumerate(doc_chunks, start=1):
                st.markdown(
                    f"**Chunk {chunk_idx} — Page {src['page']}** "
                    f"(Similarity score: `{src['score']:.3f}`)"
                )
                st.markdown(src["text"].replace("$", r"\$"))
                if chunk_idx < len(doc_chunks):
                    st.divider()
            if doc_idx < len(doc_items) - 1:
                st.markdown("---")


def _render_searched_docs_caption(searched_docs: list[str]) -> None:
    """Render a small caption showing which documents were searched for the answer."""
    if searched_docs:
        st.caption(f"Searched documents: {', '.join(searched_docs)}")


def _glossary_table_rows(
    merged_glossary: dict[str, list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    """Flatten merged glossary into table rows with Abbreviation, Full form, Document, Page."""
    rows: list[dict[str, Any]] = []
    for abbr in sorted(merged_glossary):
        for entry in merged_glossary[abbr]:
            rows.append(
                {
                    "Abbreviation": abbr,
                    "Full form": entry["full_form"],
                    "Document": entry["doc_name"],
                    "Page": entry["page"],
                }
            )
    return rows


def _render_evaluation_tab() -> None:
    """Display saved QASPER evaluation results from results.csv if available."""
    if not RESULTS_CSV.is_file():
        st.info(
            "No `results.csv` found yet. Run `python evaluate.py --limit 5` in your "
            "terminal to generate evaluation results."
        )
        return

    with RESULTS_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if not rows:
        st.info("`results.csv` is empty.")
        return

    auto_rows = [r for r in rows if r.get("correct") in ("True", "False")]
    correct_count = sum(1 for r in auto_rows if r.get("correct") == "True")
    review_count = sum(1 for r in rows if r.get("correct") == "needs manual review")
    acc = (correct_count / len(auto_rows) * 100.0) if auto_rows else 0.0

    col1, col2, col3 = st.columns(3)
    col1.metric("Evaluated Rows", len(rows))
    col2.metric("Auto-Scored Accuracy", f"{acc:.1f}% ({correct_count}/{len(auto_rows)})")
    col3.metric("Manual Review", review_count)

    st.dataframe(rows, hide_index=True, width="stretch")
    st.download_button(
        "📥 Download results.csv",
        data=RESULTS_CSV.read_bytes(),
        file_name="results.csv",
        mime="text/csv",
    )


def _collect_and_process_documents(
    selected_paper_names: list[str], uploaded_files: list[Any]
) -> tuple[
    list[dict[str, Any]],
    list[DocumentChunk],
    list[tuple[str, dict[str, dict[str, Any]]]],
    list[str],
]:
    """Combine picked and uploaded PDFs, deduplicate by MD5, enforce soft limits, and extract."""
    raw_inputs: list[tuple[str, bytes]] = []
    for name in selected_paper_names:
        path = PAPERS_DIR / name
        if path.is_file():
            raw_inputs.append((name, path.read_bytes()))
    for up_file in uploaded_files:
        raw_inputs.append((up_file.name, up_file.getvalue()))

    warnings: list[str] = []
    if len(raw_inputs) > MAX_FILES:
        warnings.append(
            f"Soft limit of {MAX_FILES} PDFs exceeded ({len(raw_inputs)} provided). "
            f"Only the first {MAX_FILES} unique files will be processed."
        )
        raw_inputs = raw_inputs[:MAX_FILES]

    seen_md5: set[str] = set()
    used_names: set[str] = set()
    loaded_docs: list[dict[str, Any]] = []
    all_chunks: list[DocumentChunk] = []
    per_doc_glossaries: list[tuple[str, dict[str, dict[str, Any]]]] = []

    for raw_name, pdf_bytes in raw_inputs:
        if len(pdf_bytes) > MAX_FILE_SIZE_BYTES:
            size_mb = len(pdf_bytes) / (1024 * 1024)
            warnings.append(
                f"Skipped '{raw_name}' ({size_mb:.1f} MB): exceeds the {MAX_FILE_SIZE_MB} MB per-file limit."
            )
            continue

        md5_hash = hashlib.md5(pdf_bytes).hexdigest()
        if md5_hash in seen_md5:
            continue
        seen_md5.add(md5_hash)

        # Disambiguate colliding filenames across distinct file contents
        display_name = raw_name
        suffix_num = 2
        while display_name in used_names:
            display_name = f"{raw_name} ({suffix_num})"
            suffix_num += 1
        used_names.add(display_name)

        try:
            page_count, doc_chunks, doc_glossary = _process_single_pdf(
                pdf_bytes, md5_hash, display_name
            )
        except PDFExtractionError as exc:
            warnings.append(f"Could not load '{display_name}': {exc}")
            continue

        loaded_docs.append(
            {
                "name": display_name,
                "md5": md5_hash,
                "pages": page_count,
                "chunks": len(doc_chunks),
                "abbreviations": len(doc_glossary),
            }
        )
        all_chunks.extend(doc_chunks)
        per_doc_glossaries.append((display_name, doc_glossary))

    return loaded_docs, all_chunks, per_doc_glossaries, warnings


def main() -> None:
    """Render the Streamlit interface and handle multi-PDF Q&A interactions."""
    local_papers = _list_local_papers()
    paper_names = [paper.name for paper in local_papers]
    _init_session_state(paper_names)

    # Sidebar: theme toggle, multi-PDF pick/upload, search options, loaded docs, actions
    with st.sidebar:
        st.header("⚙️ Settings")

        comic_theme = st.toggle("Comic theme", value=True)
        if comic_theme:
            load_css()

        selected_papers = st.multiselect(
            "Pick PDFs from papers/",
            paper_names,
            key="papers_multiselect",
        )
        uploaded_files = st.file_uploader(
            "Upload PDFs",
            type="pdf",
            accept_multiple_files=True,
            key=f"pdf_uploader_{st.session_state.uploader_key}",
        )

        top_k = st.slider(
            "Number of chunks (k)",
            min_value=1,
            max_value=15,
            value=DEFAULT_TOP_K,
            step=1,
        )

        balanced_retrieval = st.checkbox(
            "Balanced retrieval",
            value=False,
            help=(
                "Retrieve top ceil(k / selected_docs) chunks from EACH selected document "
                "so comparison questions cover every paper."
            ),
        )

        allow_general = st.checkbox(
            "Allow general knowledge for undefined abbreviations",
            value=True,
            help=(
                "When enabled, abbreviations not defined in the PDFs are answered using "
                "Gemini's general knowledge and labeled accordingly."
            ),
        )

    loaded_docs, all_chunks, per_doc_glossaries, load_warnings = (
        _collect_and_process_documents(selected_papers, uploaded_files or [])
    )

    index: TFIDFIndex | None = None
    merged_glossary: dict[str, list[dict[str, Any]]] = {}
    if loaded_docs and all_chunks:
        docs_signature = tuple((d["md5"], d["name"]) for d in loaded_docs)
        index, merged_glossary = _get_combined_index_and_glossary(
            docs_signature, all_chunks, per_doc_glossaries
        )

    # Sidebar: Loaded documents table + Include in search checkboxes + Select all/none + buttons
    allowed_docs: list[str] = []
    with st.sidebar:
        if loaded_docs:
            st.subheader("Loaded documents")
            doc_summary_rows = [
                {
                    "Document": d["name"],
                    "Pages": d["pages"],
                    "Chunks": d["chunks"],
                    "Abbr.": d["abbreviations"],
                }
                for d in loaded_docs
            ]
            st.dataframe(doc_summary_rows, hide_index=True, width="stretch")

            doc_hashes = [d["md5"] for d in loaded_docs]
            col_all, col_none = st.columns(2)
            col_all.button(
                "Select all",
                width="stretch",
                on_click=_set_all_docs_included,
                args=(doc_hashes, True),
            )
            col_none.button(
                "Select none",
                width="stretch",
                on_click=_set_all_docs_included,
                args=(doc_hashes, False),
            )

            for d in loaded_docs:
                cb_key = f"include_doc_{d['md5']}"
                if cb_key not in st.session_state:
                    st.session_state[cb_key] = True
                checked = st.checkbox(
                    f"Include in search: {d['name']}",
                    key=cb_key,
                )
                if checked:
                    allowed_docs.append(d["name"])

        st.button("🚪 Clear chat", width="stretch", on_click=_clear_chat_history)

        if loaded_docs or selected_papers or uploaded_files:
            st.button(
                "🗑️ Remove all documents",
                width="stretch",
                on_click=_remove_all_documents,
            )

        st.caption(f"Model: `{get_gemini_model()}`")

        if index is not None:
            with st.expander("Abbreviations found in this document"):
                abbr_rows = _glossary_table_rows(merged_glossary)
                if abbr_rows:
                    st.dataframe(abbr_rows, hide_index=True, width="stretch")
                else:
                    st.caption("No abbreviations found in the loaded documents.")

    _render_header(comic_theme)

    if not has_valid_api_key():
        st.warning(
            "GEMINI_API_KEY is not configured. Add your API key to the `.env` file "
            "(see `.env.example`) before asking questions."
        )

    for warn_msg in load_warnings:
        st.warning(warn_msg)

    tab_chat, tab_abbr, tab_eval = st.tabs(["💬 Chat", "📖 Abbreviations", "📊 Evaluation"])

    with tab_chat:
        if index is not None and loaded_docs:
            total_pages = sum(d["pages"] for d in loaded_docs)
            total_chunks = sum(d["chunks"] for d in loaded_docs)
            active_count = len(allowed_docs)
            st.info(
                f"**Loaded PDFs:** {len(loaded_docs)} ({active_count} active in search) | "
                f"**Total Pages:** {total_pages} | **Total Chunks:** {total_chunks} | "
                f"**Unique Abbreviations:** {len(merged_glossary)}"
            )
            if active_count == 0:
                st.warning(
                    "All documents are unticked under 'Include in search'. Tick at least one "
                    "document in the sidebar to ask questions."
                )
        else:
            st.info(
                "Pick PDFs from `papers/` or upload PDFs in the sidebar to begin."
            )

        if index is not None and allowed_docs and not st.session_state.messages:
            active_abbrs = [
                abbr
                for abbr, entries in sorted(merged_glossary.items())
                if any(e["doc_name"] in set(allowed_docs) for e in entries)
            ]
            first_abbr = active_abbrs[0] if active_abbrs else "NER"
            ex1 = f"What does {first_abbr} stand for?"
            ex2 = (
                "Compare the datasets or methods across the selected papers."
                if len(allowed_docs) > 1
                else "What is the main contribution of this paper?"
            )
            c1, c2 = st.columns(2)
            if c1.button(f"▶ {ex1}", type="primary", width="stretch"):
                st.session_state.pending_question = ex1
            if c2.button(f"▶ {ex2}", type="secondary", width="stretch"):
                st.session_state.pending_question = ex2

        chat_container = st.container()
        with chat_container:
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    if msg.get("is_error"):
                        st.error(msg["content"])
                    else:
                        if msg["role"] == "assistant":
                            _render_source_label(
                                msg.get("source_label", ""),
                                msg.get("content", ""),
                                comic_theme,
                            )
                        st.markdown(msg["content"])
                        if msg["role"] == "assistant":
                            _render_searched_docs_caption(msg.get("searched_docs", []))
                    if msg["role"] == "assistant":
                        _render_sources(
                            msg.get("sources", []),
                            not_found=msg.get("content", "")
                            .lstrip()
                            .startswith(NOT_FOUND_REPLY),
                        )

    with tab_abbr:
        if index is None:
            st.info("Load one or more PDFs to inspect extracted abbreviations.")
        else:
            abbr_rows = _glossary_table_rows(merged_glossary)
            if abbr_rows:
                st.dataframe(abbr_rows, hide_index=True, width="stretch")
            else:
                st.info("No abbreviations were detected in the loaded documents.")

    with tab_eval:
        _render_evaluation_tab()

    # Keep st.chat_input at top level so it stays pinned cleanly at the bottom
    typed_question = st.chat_input(
        "Ask a question about the selected PDFs...",
        disabled=(index is None or not allowed_docs),
    )
    question = typed_question or st.session_state.pending_question
    if st.session_state.pending_question:
        st.session_state.pending_question = None

    if question and index is not None and allowed_docs:
        history_before_turn = list(st.session_state.messages)

        with chat_container:
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching selected documents and generating answer..."):
                    result = ask_document(
                        question,
                        index,
                        glossary=merged_glossary,
                        k=top_k,
                        allowed_docs=allowed_docs,
                        balanced=balanced_retrieval,
                        allow_general=allow_general,
                        chat_history=history_before_turn,
                    )

                sources_payload = [
                    {
                        "doc_name": chunk.doc_name,
                        "page": chunk.page,
                        "score": chunk.score,
                        "text": chunk.text,
                    }
                    for chunk in result.retrieved_chunks
                ]

                failed = is_error_message(result.answer)
                display_text = (
                    result.answer.removeprefix(ERROR_PREFIX) if failed else result.answer
                )
                if failed:
                    st.error(display_text)
                else:
                    is_not_found = display_text.lstrip().startswith(NOT_FOUND_REPLY)
                    _render_source_label(result.source_label, display_text, comic_theme)
                    st.markdown(display_text)
                    _render_searched_docs_caption(result.searched_docs)
                    _render_sources(sources_payload, not_found=is_not_found)

        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": display_text,
                "source_label": "" if failed else result.source_label,
                "searched_docs": [] if failed else result.searched_docs,
                "is_error": failed,
                "sources": [] if failed else sources_payload,
            }
        )


if __name__ == "__main__":
    main()
