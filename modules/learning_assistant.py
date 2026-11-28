"""Deterministic, page-grounded learning materials for uploaded PDF chunks.

The module deliberately uses local retrieval and sentence selection instead of
inventing content. Every generated item carries the page it came from.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any

from modules.document_intelligence import DocumentChunk, retrieve_chunks
from modules.text_processor import split_sentences


def citation(chunk: DocumentChunk | dict[str, Any]) -> str:
    """Return a compact, stable citation for a chunk or passage mapping."""
    filename = chunk.filename if hasattr(chunk, "filename") else chunk.get("filename", "document")
    page = chunk.page if hasattr(chunk, "page") else chunk.get("page", "?")
    return f"[{filename}, p. {page}]"


def _terms(text: str) -> set[str]:
    return {word for word in re.findall(r"[A-Za-z]{3,}", text.lower())}


def _sentences(chunks: list[DocumentChunk], query: str = "") -> list[dict[str, Any]]:
    """Rank useful sentences while preserving their source chunk."""
    query_terms = _terms(query)
    rows: list[dict[str, Any]] = []
    for chunk in chunks:
        for index, sentence in enumerate(split_sentences(chunk.text)):
            words = _terms(sentence)
            if len(words) < 5:
                continue
            overlap = len(words & query_terms) if query_terms else 0
            # Prefer definitions, claims, and sentences with useful detail.
            signal = overlap * 10 + min(len(words), 35) / 10
            if re.search(r"\b(is|are|means|refers to|defined as|because|therefore)\b", sentence, re.I):
                signal += 2
            rows.append({"text": sentence.strip(), "chunk": chunk, "score": signal, "index": index})
    rows.sort(key=lambda row: (-row["score"], row["chunk"].page, row["index"]))
    return rows


def _unique(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        key = re.sub(r"\W+", " ", row["text"].lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        chosen.append(row)
        if len(chosen) >= limit:
            break
    return chosen


def _empty() -> dict[str, Any]:
    return {"title": "Learning material", "sections": [], "sources": [], "supported": False}


def _result(title: str, sections: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    sources = []
    for row in rows:
        source = {"filename": row["chunk"].filename, "page": row["chunk"].page}
        if source not in sources:
            sources.append(source)
    return {"title": title, "sections": sections, "sources": sources, "supported": bool(sections)}


def generate_learning_material(kind: str, chunks: list[DocumentChunk], query: str = "", count: int = 8) -> dict[str, Any]:
    """Generate one of the supported study formats from PDF chunks.

    Output sections are dictionaries with ``heading`` and ``items``. Items are
    plain dictionaries so Streamlit and future export formats can reuse them.
    """
    if not chunks:
        return _empty()
    rows = _unique(_sentences(chunks, query), max(count * 3, 12))
    if not rows:
        return _empty()
    label = kind.strip().lower()

    if "executive" in label:
        selected = rows[: min(8, count)]
        items = [{"text": row["text"], "citation": citation(row["chunk"])} for row in selected]
        return _result("Executive summary", [{"heading": "At a glance", "items": items}], selected)

    if "simple" in label:
        selected = rows[: min(6, count)]
        items = [{"text": "In simple terms: " + row["text"], "citation": citation(row["chunk"])} for row in selected]
        return _result("Simple explanation", [{"heading": "Plain-language explanation", "items": items}], selected)

    if "structured" in label or "exam notes" in label or "revision" in label or "chapter" in label:
        selected = rows[: min(12, count * 2)]
        headings = ["Core ideas", "Important details", "Revision checklist"]
        sections = [{"heading": heading, "items": []} for heading in headings]
        for index, row in enumerate(selected):
            sections[index % len(sections)]["items"].append({"text": row["text"], "citation": citation(row["chunk"])})
        title = "Chapter and revision material" if "chapter" in label or "revision" in label else kind.title()
        return _result(title, sections, selected)

    if "flashcard" in label:
        selected = rows[: min(count, len(rows))]
        cards = []
        for row in selected:
            words = row["text"].split()
            prompt = "What is the main idea of this passage?"
            if len(words) >= 5:
                prompt = f"Explain: {' '.join(words[:8])}..."
            cards.append({"front": prompt, "back": row["text"], "citation": citation(row["chunk"])})
        return _result("Flashcards", [{"heading": "Recall cards", "items": cards}], selected)

    if "mcq" in label or "multiple" in label:
        selected = rows[: min(count, len(rows))]
        questions = []
        for index, row in enumerate(selected, 1):
            answer = row["text"]
            words = answer.split()
            stem = " ".join(words[: min(10, len(words))]).rstrip(".,")
            distractors = [r["text"] for r in rows if r is not row and r["text"] != answer][:3]
            options = [answer] + distractors
            options = options[:4]
            questions.append({"question": f"Which statement is supported by the notes? ({stem}...)", "options": options, "answer": answer, "citation": citation(row["chunk"])})
        return _result("Multiple-choice questions", [{"heading": "MCQs", "items": questions}], selected)

    if "practice" in label:
        selected = rows[: min(count, len(rows))]
        questions = []
        for row in selected:
            questions.append({"question": "Write a short answer explaining this point.", "answer": row["text"], "citation": citation(row["chunk"])})
        return _result("Practice test", [{"heading": "Short-answer test", "items": questions}], selected)

    # 2/5/10-mark questions are intentionally distinguishable by mark value.
    mark_match = re.search(r"(2|5|10)", label)
    marks = int(mark_match.group(1)) if mark_match else 5
    selected = rows[: min(count, len(rows))]
    questions = []
    for row in selected:
        lead = "State" if marks == 2 else "Explain" if marks == 5 else "Discuss"
        questions.append({"question": f"{lead} the following idea in a {marks}-mark answer: {row['text']}", "answer_points": [row["text"]], "citation": citation(row["chunk"])})
    return _result(f"{marks}-mark questions", [{"heading": f"{marks}-mark practice", "items": questions}], selected)


def retrieve_for_learning(chunks: list[DocumentChunk], query: str, top_k: int = 8) -> list[tuple[DocumentChunk, float]]:
    """Public retrieval helper for callers that want to preview evidence."""
    return retrieve_chunks(chunks, query or "important concepts", top_k=top_k)
