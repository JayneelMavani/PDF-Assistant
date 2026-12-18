"""Streamlit web app for the PDF Question Answering Assistant."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import streamlit as st

from rag import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    ERROR_PREFIX,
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

PAPERS_DIR = Path(__file__).resolve().parent / "papers"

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
    """Initialize chat history and active document tracking in st.session_state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "active_doc_key" not in st.session_state:
        st.session_state.active_doc_key = None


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


def main() -> None:
    """Render the Streamlit interface and handle user Q&A interactions."""
    _init_session_state()

    st.title("PDF Question Answering Assistant")
    st.write(
        "Pick a paper from `papers/` or upload a PDF in the sidebar, then ask questions "
        "answered strictly from the document."
    )

    local_papers = _list_local_papers()

    # Sidebar: document source, retrieval k slider, general-knowledge toggle, and Clear chat
    with st.sidebar:
        st.header("Settings")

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

        if st.button("Clear chat", width="stretch"):
            st.session_state.messages = []
            st.rerun()

        st.caption(f"Model: `{get_gemini_model()}`")

    if not has_valid_api_key():
        st.warning(
            "GEMINI_API_KEY is not configured. Add your API key to the `.env` file "
            "(see `.env.example`) before asking questions."
        )

    # Load, chunk, index, and extract the abbreviation glossary (cached by PDF hash)
    index: TFIDFIndex | None = None
    glossary: dict[str, dict[str, Any]] = {}
    doc_error: str | None = None

    if pdf_bytes is not None and doc_name is not None:
        doc_hash = hashlib.sha256(pdf_bytes).hexdigest()
        doc_key = f"{doc_name}:{doc_hash}"

        if st.session_state.active_doc_key != doc_key:
            st.session_state.active_doc_key = doc_key
            st.session_state.messages = []

        try:
            pages, chunks = _load_and_chunk_pdf(pdf_bytes, doc_hash)
            index, glossary = _get_index_and_glossary(doc_hash, pages, chunks)
            st.info(
                f"**Loaded:** `{doc_name}` | **Pages:** {len(pages)} | "
                f"**Chunks:** {len(chunks)} | **Abbreviations:** {len(glossary)}"
            )
        except PDFExtractionError as exc:
            doc_error = str(exc)
    else:
        st.session_state.active_doc_key = None
        st.info("Select a PDF from `papers/` or upload one in the sidebar to begin.")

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

    if doc_error:
        st.error(doc_error)

    # Replay conversation history stored in session_state
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg.get("is_error"):
                st.error(msg["content"])
            else:
                if msg["role"] == "assistant" and msg.get("source_label"):
                    st.caption(msg["source_label"])
                st.markdown(msg["content"])
            if msg["role"] == "assistant":
                _render_sources(msg.get("sources", []))

    question = st.chat_input(
        "Ask a question about the PDF...",
        disabled=index is None,
    )

    if question and index is not None:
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
                st.caption(result.source_label)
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
