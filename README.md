# PDF Question Answering Assistant

A Python and Streamlit Retrieval-Augmented Generation (RAG) application that answers questions strictly from uploaded PDF documents or local research papers in `papers/`, with an accompanying QASPER benchmark evaluation script.

## What It Does

1. **Extracts text** page by page from PDFs using `pypdf` and detects empty or scanned (image-only) documents.
2. **Splits text** into overlapping ~700-character chunks (100-character overlap) while keeping track of page numbers.
3. **Builds a TF-IDF index** with `scikit-learn` (`TfidfVectorizer` using English stop words and `(1, 2)` n-grams).
4. **Retrieves the top-$k$ chunks** most relevant to a user's question using cosine similarity.
5. **Generates grounded answers** via the Gemini API (`google-genai` SDK), instructing the model to reply strictly from the retrieved context or say `"I couldn't find this in the document."`.
6. **Displays sources & history** in a Streamlit chat interface with a collapsible **Sources** expander showing each chunk's page number and similarity score.

## Project Structure

- `app.py` — Streamlit web application (`papers/` selector, PDF upload, top-$k$ slider, chat history, **Sources** expander).
- `rag.py` — Reusable RAG pipeline (`extract_pages`, `chunk_pages`, `build_index`, `retrieve`, `answer_question`).
- `evaluate.py` — Evaluates the pipeline against `qasper_qa_dataset.csv`, saves `results.csv`, and prints a summary table.
- `papers/` — Folder containing local PDF papers.
- `qasper_qa_dataset.csv` — Evaluation dataset with `extractive`, `yes_no`, `unanswerable`, and `free_form` questions.
- `requirements.txt` — Pinned Python dependencies.
- `.env.example` — Environment variable template (`GEMINI_API_KEY` and `GEMINI_MODEL`).

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Configure environment variables:
   - Copy `.env.example` to `.env`:
     ```bash
     cp .env.example .env
     ```
   - Set `GEMINI_API_KEY` to your Gemini API key and `GEMINI_MODEL` to your preferred model (for example `gemini-3.1-flash-lite`).

## Running the Streamlit App

```bash
streamlit run app.py
```

- Use the sidebar to pick a PDF from `papers/` or upload your own PDF.
- Adjust the **Number of chunks (k)** slider (default `4`).
- Ask questions in the chat box, inspect page citations in **Sources**, or click **Clear chat** to reset the conversation.

## Running Evaluation

Test on the first 5 questions first (with a 4-second delay between API calls by default):

```bash
python evaluate.py --limit 5
```

Run the full dataset evaluation:

```bash
python evaluate.py
```

Optional flags:
- `--limit N` — Evaluate only the first `N` rows.
- `--k K` — Number of chunks to retrieve per question (default: `4`).
- `--delay SECONDS` — Seconds to sleep between API calls (default: `4.0`).

Results are saved to `results.csv`, and a per-`answer_type` accuracy summary table is printed to the terminal (`free_form` questions are marked `needs manual review`).
