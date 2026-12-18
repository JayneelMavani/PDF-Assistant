"""Streamlit web app for the PDF Question Answering Assistant."""

from __future__ import annotations

import csv
import hashlib
import html
from pathlib import Path
from typing import Any

import streamlit as st

from rag import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    ERROR_PREFIX,
    LABEL_GENERAL_KNOWLEDGE,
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
)
from styles import load_css

PAPERS_DIR = Path(__file__).resolve().parent / "papers"
RESULTS_CSV = Path(__file__).resolve().parent / "results.csv"

st.set_page_config(
    page_title="PDF Question Answering Assistant",
    page_icon="📄",
    layout="centered",
)


@st.cache_data(show_spinner=False)
def _load_and_chunk_pdf(
    pdf_bytes: bytes, doc_hash: str
) -> tuple[list[tuple[int, str]], list[DocumentChunk]]:
    """Extract PDF pages and split them into overlapping chunks (cached by file hash)."""
    _ = doc_hash
    pages = extract_pages(pdf_bytes)
    chunks = chunk_pages(pages, size=DEFAULT_CHUNK_SIZE, overlap=DEFAULT_CHUNK_OVERLAP)
    return pages, chunks


@st.cache_resource(show_spinner=False)
def _get_index_and_glossary(
    doc_hash: str,
    _pages: list[tuple[int, str]],
    _chunks: list[DocumentChunk],
) -> tuple[TFIDFIndex, dict[str, dict[str, Any]]]:
    """Build and cache the TF-IDF search index together with the abbreviation glossary."""
    _ = doc_hash
    index = build_index(_chunks)
    glossary = build_glossary(_pages)
    return index, glossary


def _list_local_papers() -> list[Path]:
    """Return sorted PDF paths found inside the local papers/ directory."""
    if not PAPERS_DIR.is_dir():
        return []
    return sorted(PAPERS_DIR.glob("*.pdf"))


def _init_session_state() -> None:
    """Initialize chat history, pending example prompt, and active document tracking."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "active_doc_key" not in st.session_state:
        st.session_state.active_doc_key = None
    if "pending_question" not in st.session_state:
        st.session_state.pending_question = None


def _render_header(comic_theme: bool) -> None:
    """Render the comic-book header (or standard Streamlit title when theme is off)."""
    if not comic_theme:
        st.title("PDF Question Answering Assistant")
        st.write(
            "Pick a paper from `papers/` or upload a PDF in the sidebar, then ask questions "
            "answered strictly from the document."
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
                Pick a paper from <code>papers/</code> or upload a PDF in the sidebar, then ask questions grounded strictly in the document.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_source_label(label: str, comic_theme: bool) -> None:
    """Render the 'From document' or 'General knowledge' label as a comic sticker."""
    if not label:
        return
    if not comic_theme:
        st.caption(label)
        return
    modifier = (
        "comic-sticker--general"
        if label == LABEL_GENERAL_KNOWLEDGE
        else "comic-sticker--doc"
    )
    safe_label = html.escape(label)
    st.markdown(
        f'<span class="comic-sticker {modifier}">{safe_label}</span>',
        unsafe_allow_html=True,
    )


def _render_sources(sources: list[dict[str, Any]]) -> None:
    """Render the retrieved chunks inside a collapsible 'Sources' expander."""
    if not sources:
        return
    with st.expander("Sources"):
        for idx, src in enumerate(sources, start=1):
            st.markdown(
                f"**Chunk {idx} — Page {src['page']}** "
                f"(Similarity score: `{src['score']:.3f}`)"
            )
            st.markdown(src["text"].replace("$", r"\$"))
            if idx < len(sources):
                st.divider()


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


def main() -> None:
    """Render the Streamlit interface and handle user Q&A interactions."""
    _init_session_state()

    local_papers = _list_local_papers()

    # Sidebar: theme toggle, document source, k slider, general knowledge toggle, Clear chat
    with st.sidebar:
        st.header("⚙️ Settings")

        comic_theme = st.toggle("Comic theme", value=True)
        if comic_theme:
            load_css()

        source_options = (
            ["Pick from papers/", "Upload a PDF"]
            if local_papers
            else ["Upload a PDF", "Pick from papers/"]
        )
        source_mode = st.radio("PDF source", source_options)

        doc_name: str | None = None
        pdf_bytes: bytes | None = None

        if source_mode == "Pick from papers/":
            if local_papers:
                paper_names = [paper.name for paper in local_papers]
                selected_name = st.selectbox("Select a PDF from papers/", paper_names)
                selected_path = PAPERS_DIR / selected_name
                doc_name = selected_name
                pdf_bytes = selected_path.read_bytes()
            else:
                st.info("No PDF files found in the `papers/` folder.")
        else:
            uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
            if uploaded_file is not None:
                doc_name = uploaded_file.name
                pdf_bytes = uploaded_file.getvalue()

        top_k = st.slider(
            "Number of chunks (k)",
            min_value=1,
            max_value=15,
            value=DEFAULT_TOP_K,
            step=1,
        )

        allow_general = st.checkbox(
            "Allow general knowledge for undefined abbreviations",
            value=True,
            help=(
                "When enabled, abbreviations not defined in the PDF are answered using "
                "Gemini's general knowledge and labeled accordingly."
            ),
        )

        if st.button("🚪 Clear chat", width="stretch"):
            st.session_state.messages = []
            st.session_state.pending_question = None
            st.rerun()

        st.caption(f"Model: `{get_gemini_model()}`")

    _render_header(comic_theme)

    if not has_valid_api_key():
        st.warning(
            "GEMINI_API_KEY is not configured. Add your API key to the `.env` file "
            "(see `.env.example`) before asking questions."
        )

    # Load, chunk, index, and extract the abbreviation glossary (cached by PDF hash)
    index: TFIDFIndex | None = None
    glossary: dict[str, dict[str, Any]] = {}
    doc_error: str | None = None
    pages_count = 0
    chunks_count = 0

    if pdf_bytes is not None and doc_name is not None:
        doc_hash = hashlib.sha256(pdf_bytes).hexdigest()
        doc_key = f"{doc_name}:{doc_hash}"

        if st.session_state.active_doc_key != doc_key:
            st.session_state.active_doc_key = doc_key
            st.session_state.messages = []
            st.session_state.pending_question = None

        try:
            pages, chunks = _load_and_chunk_pdf(pdf_bytes, doc_hash)
            index, glossary = _get_index_and_glossary(doc_hash, pages, chunks)
            pages_count = len(pages)
            chunks_count = len(chunks)
        except PDFExtractionError as exc:
            doc_error = str(exc)
    else:
        st.session_state.active_doc_key = None

    # Sidebar glossary expander listing all abbreviations found in the active PDF
    if index is not None:
        with st.sidebar:
            with st.expander("Abbreviations found in this document"):
                if glossary:
                    table_rows = [
                        {
                            "Abbreviation": abbr,
                            "Full form": info["full_form"],
                            "Page": info["page"],
                        }
                        for abbr, info in sorted(glossary.items())
                    ]
                    st.dataframe(table_rows, hide_index=True, width="stretch")
                else:
                    st.caption("No abbreviations found in this document.")

    tab_chat, tab_abbr, tab_eval = st.tabs(["💬 Chat", "📖 Abbreviations", "📊 Evaluation"])

    with tab_chat:
        if doc_error:
            st.error(doc_error)
        elif index is not None and doc_name is not None:
            st.info(
                f"**Loaded:** `{doc_name}` | **Pages:** {pages_count} | "
                f"**Chunks:** {chunks_count} | **Abbreviations:** {len(glossary)}"
            )
        else:
            st.info("Select a PDF from `papers/` or upload one in the sidebar to begin.")

        # Quick example-question buttons when chat is empty
        if index is not None and not st.session_state.messages:
            first_abbr = next(iter(sorted(glossary)), "NER") if glossary else "NER"
            ex1 = f"What does {first_abbr} stand for?"
            ex2 = "What is the main contribution of this paper?"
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
                            _render_source_label(msg.get("source_label", ""), comic_theme)
                        st.markdown(msg["content"])
                    if msg["role"] == "assistant":
                        _render_sources(msg.get("sources", []))

    with tab_abbr:
        if index is None:
            st.info("Load a PDF to inspect extracted abbreviations.")
        elif glossary:
            abbr_rows = [
                {
                    "Abbreviation": abbr,
                    "Full form": info["full_form"],
                    "Page": info["page"],
                }
                for abbr, info in sorted(glossary.items())
            ]
            st.dataframe(abbr_rows, hide_index=True, width="stretch")
        else:
            st.info("No abbreviations were detected in this document.")

    with tab_eval:
        _render_evaluation_tab()

    # Keep st.chat_input at top level so it stays pinned cleanly at the bottom
    typed_question = st.chat_input(
        "Ask a question about the PDF...",
        disabled=index is None,
    )
    question = typed_question or st.session_state.pending_question
    if st.session_state.pending_question:
        st.session_state.pending_question = None

    if question and index is not None:
        with chat_container:
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching document and generating answer..."):
                    result = ask_document(
                        question,
                        index,
                        glossary=glossary,
                        k=top_k,
                        allow_general=allow_general,
                    )

                sources_payload = [
                    {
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
                    _render_source_label(result.source_label, comic_theme)
                    st.markdown(display_text)
                    _render_sources(sources_payload)

        st.session_state.messages.append({"role": "user", "content": question})
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": display_text,
                "source_label": "" if failed else result.source_label,
                "is_error": failed,
                "sources": [] if failed else sources_payload,
            }
        )


if __name__ == "__main__":
    main()
