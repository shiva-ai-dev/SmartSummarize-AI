from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from dataclasses import dataclass, asdict
from typing import Iterable

from modules.text_processor import clean_text, split_sentences

_MAX_CACHED_INDEXES = 3
_TFIDF_INDEX_CACHE: OrderedDict[str, tuple[object, object]] = OrderedDict()
_QA_PIPELINE = None
_QA_PIPELINE_FAILED = False


@dataclass
class DocumentChunk:
    document_id: str
    filename: str
    page: int
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _clean_pdf_page_text(page_text: str) -> str:
    """Remove repeated website/footer boilerplate commonly found in question PDFs."""
    lines = [line.strip() for line in page_text.replace("\r", "").split("\n") if line.strip()]
    useful_lines = []
    seen_lines = set()
    for line in lines:
        normalized = re.sub(r"\s+", " ", line).strip()
        url_count = len(re.findall(r"(?:https?://|www\.)\S+", normalized, re.I))
        word_count = len(re.findall(r"[A-Za-z]{2,}", normalized))
        # Drop URL-only banners, Telegram/social footer lines, and duplicates.
        if url_count >= 2 or (url_count >= 1 and word_count < 10):
            continue
        key = normalized.lower()
        if key in seen_lines:
            continue
        seen_lines.add(key)
        useful_lines.append(normalized)
    cleaned = clean_text(" ".join(useful_lines))
    # Remove any remaining inline URLs without destroying surrounding text.
    return re.sub(r"(?:https?://|www\.)\S+", " ", cleaned, flags=re.I).strip()


def build_chunks(filename: str, page_texts: list[str], chunk_words: int = 180) -> list[DocumentChunk]:
    """Create page-aware chunks while preserving document and page provenance."""
    document_id = re.sub(r"[^a-zA-Z0-9_-]+", "-", filename).strip("-").lower() or "document"
    chunks: list[DocumentChunk] = []
    for page_number, page_text in enumerate(page_texts, start=1):
        words = _clean_pdf_page_text(page_text).split()
        for start in range(0, len(words), chunk_words):
            text = " ".join(words[start:start + chunk_words]).strip()
            if text:
                chunks.append(DocumentChunk(document_id, filename, page_number, text))
    return chunks


def _chunks_fingerprint(chunks: list[DocumentChunk]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk.filename.encode("utf-8", "ignore"))
        digest.update(b"\x00")
        digest.update(str(chunk.page).encode())
        digest.update(chunk.text.encode("utf-8", "ignore"))
    return digest.hexdigest()


def _get_tfidf_index(chunks: list[DocumentChunk]):
    """Cache the TF-IDF matrix so repeat questions only vectorize the query.

    Fitting the vectorizer over every chunk on each chat message is the main
    latency source for large PDFs; the fingerprint keeps the cache correct when
    the upload changes.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    key = _chunks_fingerprint(chunks)
    cached = _TFIDF_INDEX_CACHE.get(key)
    if cached is not None:
        _TFIDF_INDEX_CACHE.move_to_end(key)
        return cached

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=12000)
    matrix = vectorizer.fit_transform([chunk.text for chunk in chunks])
    _TFIDF_INDEX_CACHE[key] = (vectorizer, matrix)
    while len(_TFIDF_INDEX_CACHE) > _MAX_CACHED_INDEXES:
        _TFIDF_INDEX_CACHE.popitem(last=False)
    return vectorizer, matrix


def retrieve_chunks(chunks: list[DocumentChunk], query: str, top_k: int = 5) -> list[tuple[DocumentChunk, float]]:
    """Hybrid retrieval: TF-IDF similarity plus keyword overlap, with no external API."""
    if not chunks or not query.strip():
        return []
    try:
        from sklearn.metrics.pairwise import cosine_similarity

        vectorizer, matrix = _get_tfidf_index(chunks)
        query_vector = vectorizer.transform([query])
        scores = cosine_similarity(query_vector, matrix).ravel()
    except Exception:
        query_terms = set(re.findall(r"[a-zA-Z]{3,}", query.lower()))
        scores = [sum(term in chunk.text.lower() for term in query_terms) / max(len(query_terms), 1) for chunk in chunks]

    query_terms = set(re.findall(r"[a-zA-Z]{3,}", query.lower()))
    ranked = []
    for chunk, score in zip(chunks, scores):
        overlap = sum(term in chunk.text.lower() for term in query_terms) / max(len(query_terms), 1)
        hybrid_score = (float(score) * 0.75) + (overlap * 0.25)
        ranked.append((chunk, hybrid_score))
    return sorted(ranked, key=lambda item: item[1], reverse=True)[:top_k]


def grounded_answer(
    question: str,
    retrieved: list[tuple[DocumentChunk, float]],
    answer_style: str = "Direct answer",
) -> dict:
    """Produce a document-grounded answer with exact filename/page citations.

    This intentionally refuses unsupported questions instead of guessing. The
    answer is extractive by default, so every sentence can be traced to a PDF.
    """
    if not question.strip():
        return {"answer": "Please enter a question.", "sources": [], "passages": [], "supported": False}
    if not retrieved or retrieved[0][1] <= 0:
        return {
            "answer": "I could not find supporting information in the uploaded documents.",
            "sources": [], "passages": [], "supported": False,
        }

    sentences: list[tuple[float, str, DocumentChunk]] = []
    question_terms = set(re.findall(r"[a-zA-Z]{3,}", question.lower()))
    for chunk, retrieval_score in retrieved:
        for sentence in split_sentences(chunk.text):
            terms = set(re.findall(r"[a-zA-Z]{3,}", sentence.lower()))
            overlap = len(question_terms & terms) / max(len(question_terms), 1)
            sentences.append((retrieval_score + overlap, sentence, chunk))
    sentences.sort(key=lambda item: item[0], reverse=True)

    selected: list[str] = []
    passages: list[dict] = []
    sources: list[dict] = []
    seen = set()
    for score, sentence, chunk in sentences:
        key = sentence.lower()
        if key in seen:
            continue
        seen.add(key)
        selected.append(sentence)
        source = {"filename": chunk.filename, "page": chunk.page}
        if source not in sources:
            sources.append(source)
        passages.append({"text": sentence, "filename": chunk.filename, "page": chunk.page, "score": round(score, 3)})
        if len(selected) >= 3:
            break

    answer = " ".join(selected)
    if answer_style == "Explain simply":
        answer = "In simple terms: " + answer
    elif answer_style == "Key points":
        answer = "\n".join(f"• {sentence}" for sentence in selected)

    return {"answer": answer, "sources": sources, "passages": passages, "supported": bool(selected)}


def _is_overview_question(question: str) -> bool:
    terms = set(re.findall(r"[a-zA-Z]{3,}", question.lower()))
    overview_terms = {
        "summarize", "summary", "overview", "about", "topics", "topic",
        "contents", "content", "explain", "main", "important", "covered",
        "document", "unit", "chapter", "notes",
    }
    return bool(terms & overview_terms)


def overview_answer(question: str, chunks: list[DocumentChunk]) -> dict:
    """Answer broad document questions from the most informative extracted sentences."""
    if not chunks:
        return {"answer": "No readable text was extracted from the uploaded PDF.", "sources": [], "passages": [], "supported": False}
    ranked: list[tuple[int, str, DocumentChunk]] = []
    for chunk in chunks:
        for sentence in split_sentences(chunk.text):
            words = re.findall(r"[a-zA-Z]{3,}", sentence)
            if len(words) >= 6:
                ranked.append((len(words), sentence, chunk))
    ranked.sort(key=lambda item: item[0], reverse=True)
    selected = ranked[:6]
    if not selected:
        return {"answer": "I could not extract readable sentences from this PDF.", "sources": [], "passages": [], "supported": False}
    answer = " ".join(item[1] for item in selected)
    sources = []
    passages = []
    for _, sentence, chunk in selected:
        source = {"filename": chunk.filename, "page": chunk.page}
        if source not in sources:
            sources.append(source)
        passages.append({"text": sentence, "filename": chunk.filename, "page": chunk.page})
    return {"answer": answer, "sources": sources, "passages": passages, "supported": True}


def _get_qa_pipeline():
    """Load the extractive QA model once per process and reuse it for all chats."""
    global _QA_PIPELINE, _QA_PIPELINE_FAILED
    if _QA_PIPELINE is not None or _QA_PIPELINE_FAILED:
        return _QA_PIPELINE
    try:
        import streamlit as st
        from transformers import pipeline

        @st.cache_resource(show_spinner=False)
        def _load():
            return pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

        _QA_PIPELINE = _load()
    except Exception:
        _QA_PIPELINE_FAILED = True
        _QA_PIPELINE = None
    return _QA_PIPELINE


def ai_grounded_answer(
    question: str,
    retrieved: list[tuple[DocumentChunk, float]],
    all_chunks: list[DocumentChunk] | None = None,
    answer_style: str = "Direct answer",
) -> dict:
    """Answer a question from PDF context without inventing unsupported facts.

    The optional local QA model improves concise answers. If it is unavailable,
    the extractive, page-cited answer is always used instead.
    """
    if all_chunks and _is_overview_question(question):
        result = overview_answer(question, all_chunks)
        if answer_style == "Explain simply" and result["supported"]:
            result["answer"] = "In simple terms: " + result["answer"]
        elif answer_style == "Key points" and result["supported"]:
            result["answer"] = "\n".join(
                f"• {passage['text']}" for passage in result["passages"]
            )
        return result

    fallback = grounded_answer(question, retrieved, answer_style=answer_style)
    if not fallback["supported"]:
        return fallback

    qa = _get_qa_pipeline()
    if qa is None:
        return fallback

    contexts = [(chunk, score) for chunk, score in retrieved[:5] if score > 0]
    if not contexts:
        return fallback
    try:
        # One batched QA call is faster than looping the model per chunk.
        outputs = qa(
            [{"question": question, "context": chunk.text} for chunk, _ in contexts],
        )
        if isinstance(outputs, dict):
            outputs = [outputs]
        answers = []
        for (chunk, _), output in zip(contexts, outputs):
            if output.get("score", 0) >= 0.08 and output.get("answer", "").strip():
                answers.append((output["score"], output["answer"].strip(), chunk))
        if answers:
            answers.sort(key=lambda item: item[0], reverse=True)
            _, answer, chunk = answers[0]
            return {
                "answer": answer,
                "sources": [{"filename": chunk.filename, "page": chunk.page}],
                "passages": [{"text": chunk.text, "filename": chunk.filename, "page": chunk.page}],
                "supported": True,
            }
    except Exception:
        pass
    return fallback


def document_facts(chunks: list[DocumentChunk], count: int = 8) -> list[dict]:

    """Return high-signal sentences as facts with provenance."""
    candidates = []
    for chunk in chunks:
        for sentence in split_sentences(chunk.text):
            words = re.findall(r"[a-zA-Z]{3,}", sentence)
            if len(words) >= 8:
                candidates.append({"fact": sentence, "filename": chunk.filename, "page": chunk.page, "score": len(words)})
    return sorted(candidates, key=lambda item: item["score"], reverse=True)[:count]


def extractive_executive_summary(chunks: list[DocumentChunk]) -> str:
    """Create a dependable local executive summary when a generation model is unavailable."""
    text = " ".join(chunk.text for chunk in chunks)
    sentences = split_sentences(text)
    if not sentences:
        return "No readable text was found in the uploaded documents."
    return " ".join(sentences[: min(8, len(sentences))])


def compare_documents(chunks: list[DocumentChunk], left_filename: str, right_filename: str) -> dict:
    left = " ".join(c.text for c in chunks if c.filename == left_filename)
    right = " ".join(c.text for c in chunks if c.filename == right_filename)
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
        matrix = TfidfVectorizer(stop_words="english").fit_transform([left, right])
        similarity = round(float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0]) * 100, 1)
    except Exception:
        similarity = 0.0
    left_words = set(re.findall(r"[a-zA-Z]{4,}", left.lower()))
    right_words = set(re.findall(r"[a-zA-Z]{4,}", right.lower()))
    return {
        "similarity_percent": similarity,
        "shared_topics": sorted(left_words & right_words, key=lambda word: -(left.lower().count(word) + right.lower().count(word)))[:15],
        "unique_left": sorted(left_words - right_words)[:15],
        "unique_right": sorted(right_words - left_words)[:15],
    }
