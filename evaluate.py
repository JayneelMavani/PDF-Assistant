"""Evaluation script for the PDF Question Answering Assistant on qasper_qa_dataset.csv.

Workflow:
1. Read questions from qasper_qa_dataset.csv (optionally limited via --limit N).
2. Group questions by `document` so each PDF in papers/ is extracted and indexed once.
3. Run the exact same RAG pipeline (extract -> chunk -> build_index -> retrieve -> answer_question).
4. Sleep between Gemini API calls (default 4s) to respect free-tier rate limits.
5. Score answers according to `answer_type`, write results.csv, and print a summary table.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from rag import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_TOP_K,
    PDFExtractionError,
    ask_document,
    build_glossary,
    build_index,
    chunk_pages,
    extract_pages,
    has_valid_api_key,
    is_error_message,
    merge_glossaries,
    retrieve,
)

RESULTS_COLUMNS = [
    "id",
    "question",
    "expected_answer",
    "model_answer",
    "answer_type",
    "correct",
]


def resolve_paper_path(papers_dir: Path, document_name: str) -> Path:
    """Resolve a CSV document filename (e.g. 1908.05828.pdf) to papers/ (e.g. 1908.05828v1.pdf)."""
    direct_path = papers_dir / document_name
    if direct_path.is_file():
        return direct_path

    # Match arXiv versioned filenames such as <stem>v1.pdf or <stem>v2.pdf
    stem = Path(document_name).stem
    versioned_matches = sorted(papers_dir.glob(f"{stem}v*.pdf"))
    if versioned_matches:
        return versioned_matches[0]

    prefix_matches = sorted(papers_dir.glob(f"{stem}*.pdf"))
    if prefix_matches:
        return prefix_matches[0]

    raise FileNotFoundError(
        f"Could not find PDF '{document_name}' inside '{papers_dir}'."
    )


def parse_semicolon_keywords(raw_keywords: str) -> list[str]:
    """Split semicolon-separated expected keywords into cleaned lowercase strings."""
    return [kw.strip().lower() for kw in (raw_keywords or "").split(";") if kw.strip()]


def score_answer(
    model_answer: str,
    answer_type: str,
    expected_answer: str,
    expected_keywords: str,
) -> bool | str:
    """Score a model answer according to its QASPER answer_type."""
    kind = (answer_type or "").strip().lower()
    if kind == "free_form":
        return "needs manual review"

    if is_error_message(model_answer):
        return False

    ans_lower = model_answer.strip().lower()

    if kind == "extractive":
        keywords = parse_semicolon_keywords(expected_keywords)
        if not keywords and expected_answer.strip():
            keywords = [expected_answer.strip().lower()]
        return any(kw in ans_lower for kw in keywords)

    if kind == "yes_no":
        expected = expected_answer.strip().lower()
        if "couldn't find this in the document" in ans_lower:
            return False
        leading_match = re.match(r"^\s*(yes|no)\b", ans_lower)
        if leading_match:
            return leading_match.group(1) == expected
        has_yes = bool(re.search(r"\byes\b", ans_lower))
        has_no = bool(re.search(r"\bno\b", ans_lower))
        if expected == "yes":
            return has_yes and not has_no
        if expected == "no":
            return has_no and not has_yes
        return False

    if kind == "unanswerable":
        not_found_phrases = (
            "couldn't find this in the document",
            "could not find this in the document",
            "not found in the document",
            "cannot be found in the document",
        )
        return any(phrase in ans_lower for phrase in not_found_phrases)

    # Fallback for any unexpected answer_type
    return "needs manual review"


def _print_summary_table(
    results: list[dict[str, Any]],
    *,
    retrieval_hits: int | None = None,
    retrieval_total: int | None = None,
) -> None:
    """Print per-answer_type accuracy, overall auto-scored accuracy, and optional hit rate."""
    by_type: dict[str, list[bool | str]] = defaultdict(list)
    for row in results:
        by_type[row["answer_type"]].append(row["correct"])

    print("\n" + "=" * 68)
    print(f"{'Answer Type':<16} | {'Total':>5} | {'Correct':>7} | {'Accuracy / Status':<25}")
    print("-" * 68)

    auto_total = 0
    auto_correct = 0
    manual_review_count = 0

    for answer_type in sorted(by_type):
        outcomes = by_type[answer_type]
        total = len(outcomes)
        if answer_type == "free_form":
            manual_review_count += total
            print(f"{answer_type:<16} | {total:>5} | {'-':>7} | needs manual review")
            continue

        scored = [val for val in outcomes if isinstance(val, bool)]
        correct = sum(1 for val in scored if val)
        auto_total += len(scored)
        auto_correct += correct
        pct = (correct / len(scored) * 100.0) if scored else 0.0
        print(f"{answer_type:<16} | {total:>5} | {correct:>7} | {pct:6.1f}%")

    print("-" * 68)
    overall_pct = (auto_correct / auto_total * 100.0) if auto_total else 0.0
    print(
        f"{'OVERALL (auto)':<16} | {auto_total:>5} | {auto_correct:>7} | {overall_pct:6.1f}%"
    )
    print(f"Free-form rows needing manual review: {manual_review_count}")
    if retrieval_hits is not None and retrieval_total:
        hit_pct = retrieval_hits / retrieval_total * 100.0
        print(f"Retrieval hit rate: {retrieval_hits}/{retrieval_total} ({hit_pct:.1f}%)")
    print("=" * 68)


def run_evaluation(
    dataset_path: str | Path = "qasper_qa_dataset.csv",
    papers_dir: str | Path = "papers",
    output_path: str | Path = "results.csv",
    *,
    top_k: int = DEFAULT_TOP_K,
    delay_seconds: float = 4.0,
    limit: int | None = None,
    all_docs: bool = False,
) -> list[dict[str, Any]]:
    """Run evaluation on qasper_qa_dataset.csv, save results.csv, and print summary."""
    csv_file = Path(dataset_path)
    papers_folder = Path(papers_dir)
    out_file = Path(output_path)

    if not csv_file.is_file():
        raise FileNotFoundError(f"Dataset file not found: {csv_file}")
    if not papers_folder.is_dir():
        raise FileNotFoundError(f"Papers directory not found: {papers_folder}")
    if not has_valid_api_key():
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Please add it to your .env file before running evaluate.py."
        )

    with csv_file.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))

    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError("No questions found to evaluate.")

    indexed_results: list[tuple[int, dict[str, Any]]] = []
    api_calls_made = 0
    processed_count = 0
    total_questions = len(rows)
    retrieval_hits = 0
    retrieval_total = 0

    if all_docs:
        all_pdf_files = sorted(papers_folder.glob("*.pdf"))
        if not all_pdf_files:
            raise FileNotFoundError(f"No PDF files found inside '{papers_folder}'.")

        combined_chunks = []
        per_doc_glossaries = []
        for pdf_file in all_pdf_files:
            pages = extract_pages(pdf_file)
            combined_chunks.extend(
                chunk_pages(
                    pages,
                    size=DEFAULT_CHUNK_SIZE,
                    overlap=DEFAULT_CHUNK_OVERLAP,
                    doc_name=pdf_file.name,
                )
            )
            per_doc_glossaries.append((pdf_file.name, build_glossary(pages, doc_name=pdf_file.name)))

        combined_index = build_index(combined_chunks)
        merged_glossary = merge_glossaries(per_doc_glossaries)
        print(
            f"\nIndexed ALL {len(all_pdf_files)} PDFs together "
            f"({len(combined_chunks)} chunks) for multi-doc evaluation."
        )

        for original_pos, row in enumerate(rows):
            if api_calls_made > 0 and delay_seconds > 0:
                time.sleep(delay_seconds)

            target_pdf = resolve_paper_path(papers_folder, row["document"].strip())
            question = row["question"].strip()
            result = ask_document(
                question,
                combined_index,
                glossary=merged_glossary,
                k=top_k,
                allow_general=False,
            )
            model_answer = result.answer
            processed_count += 1
            if result.retrieved_chunks:
                api_calls_made += 1
                retrieved_for_hit = result.retrieved_chunks
            else:
                retrieved_for_hit = retrieve(question, combined_index, k=top_k)

            hit = any(c.doc_name == target_pdf.name for c in retrieved_for_hit)
            retrieval_total += 1
            if hit:
                retrieval_hits += 1

            correct = score_answer(
                model_answer=model_answer,
                answer_type=row["answer_type"],
                expected_answer=row["expected_answer"],
                expected_keywords=row["expected_keywords"],
            )
            print(
                f"  [{processed_count}/{total_questions}] id={row['id']} "
                f"({row['answer_type']}) -> correct={correct} | retrieval_hit={hit}"
            )
            print(f"    Q: {question}")
            print(f"    A: {model_answer}")

            indexed_results.append(
                (
                    original_pos,
                    {
                        "id": row["id"],
                        "question": question,
                        "expected_answer": row["expected_answer"],
                        "model_answer": model_answer,
                        "answer_type": row["answer_type"],
                        "correct": correct,
                    },
                )
            )
    else:
        # Group questions by document so each PDF is extracted and indexed only once
        grouped: dict[str, list[tuple[int, dict[str, str]]]] = defaultdict(list)
        for original_pos, row in enumerate(rows):
            grouped[row["document"].strip()].append((original_pos, row))

        for doc_name, doc_items in grouped.items():
            pdf_path = resolve_paper_path(papers_folder, doc_name)
            print(
                f"\nIndexing document: {doc_name} -> {pdf_path.name} ({len(doc_items)} questions)"
            )
            try:
                pages = extract_pages(pdf_path)
                chunks = chunk_pages(
                    pages,
                    size=DEFAULT_CHUNK_SIZE,
                    overlap=DEFAULT_CHUNK_OVERLAP,
                    doc_name=pdf_path.name,
                )
                index = build_index(chunks)
                glossary = build_glossary(pages, doc_name=pdf_path.name)
            except PDFExtractionError as exc:
                print(f"  [ERROR] Failed to process {pdf_path.name}: {exc}", file=sys.stderr)
                for original_pos, row in doc_items:
                    indexed_results.append(
                        (
                            original_pos,
                            {
                                "id": row["id"],
                                "question": row["question"],
                                "expected_answer": row["expected_answer"],
                                "model_answer": f"[Error] {exc}",
                                "answer_type": row["answer_type"],
                                "correct": (
                                    "needs manual review"
                                    if row["answer_type"].strip().lower() == "free_form"
                                    else False
                                ),
                            },
                        )
                    )
                continue

            for original_pos, row in doc_items:
                if api_calls_made > 0 and delay_seconds > 0:
                    time.sleep(delay_seconds)

                question = row["question"].strip()
                result = ask_document(
                    question,
                    index,
                    glossary=glossary,
                    k=top_k,
                    allow_general=False,
                )
                model_answer = result.answer
                processed_count += 1
                if result.retrieved_chunks:
                    api_calls_made += 1

                correct = score_answer(
                    model_answer=model_answer,
                    answer_type=row["answer_type"],
                    expected_answer=row["expected_answer"],
                    expected_keywords=row["expected_keywords"],
                )

                print(
                    f"  [{processed_count}/{total_questions}] id={row['id']} "
                    f"({row['answer_type']}) -> correct={correct}"
                )
                print(f"    Q: {question}")
                print(f"    A: {model_answer}")

                indexed_results.append(
                    (
                        original_pos,
                        {
                            "id": row["id"],
                            "question": question,
                            "expected_answer": row["expected_answer"],
                            "model_answer": model_answer,
                            "answer_type": row["answer_type"],
                            "correct": correct,
                        },
                    )
                )

    indexed_results.sort(key=lambda item: item[0])
    final_results = [item[1] for item in indexed_results]

    with out_file.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULTS_COLUMNS)
        writer.writeheader()
        writer.writerows(final_results)

    print(f"\nSaved {len(final_results)} rows to {out_file}")
    _print_summary_table(
        final_results,
        retrieval_hits=retrieval_hits if all_docs else None,
        retrieval_total=retrieval_total if all_docs else None,
    )
    return final_results


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and execute the QASPER evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate the PDF QA Assistant on qasper_qa_dataset.csv."
    )
    parser.add_argument(
        "--dataset",
        default="qasper_qa_dataset.csv",
        help="Path to the evaluation CSV file (default: qasper_qa_dataset.csv).",
    )
    parser.add_argument(
        "--papers-dir",
        default="papers",
        help="Directory containing PDF papers (default: papers).",
    )
    parser.add_argument(
        "--output",
        default="results.csv",
        help="Output CSV path for detailed results (default: results.csv).",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of chunks to retrieve per question (default: {DEFAULT_TOP_K}).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=4.0,
        help="Seconds to sleep between API calls (default: 4.0).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional limit on number of questions to evaluate (e.g. --limit 5).",
    )
    parser.add_argument(
        "--all-docs",
        action="store_true",
        help="Index all PDFs in papers/ together and report retrieval hit rate.",
    )
    args = parser.parse_args(argv)

    if args.k < 1:
        print("Error: --k must be at least 1.", file=sys.stderr)
        return 1
    if args.limit is not None and args.limit < 1:
        print("Error: --limit must be at least 1.", file=sys.stderr)
        return 1

    try:
        run_evaluation(
            dataset_path=args.dataset,
            papers_dir=args.papers_dir,
            output_path=args.output,
            top_k=args.k,
            delay_seconds=args.delay,
            limit=args.limit,
            all_docs=args.all_docs,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
