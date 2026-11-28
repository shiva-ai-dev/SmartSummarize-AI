"""Reusable, local-first analysis for comparing multiple PDF documents.

The functions in this module deliberately return explainable heuristic results. They
reuse the application's PDF reader, document-intelligence chunking, and keyword
extractor, while remaining usable in tests or deployments without an LLM/API key.
"""
from __future__ import annotations

import itertools
import re
from collections import Counter
from typing import Any, Iterable

from modules.document_intelligence import build_chunks, compare_documents
from modules.keyword_extractor import extract_keywords
from modules.text_processor import clean_text, split_sentences


TOPIC_LEXICONS: dict[str, set[str]] = {
    "Methods & measurement": {"method", "methodology", "survey", "experiment", "measure", "sample", "participants", "analysis", "dataset"},
    "Technology & computing": {"algorithm", "software", "model", "data", "machine", "digital", "system", "technology", "computer"},
    "Health & medicine": {"patient", "clinical", "health", "disease", "treatment", "medical", "therapy", "symptom", "hospital"},
    "Education & learning": {"student", "school", "learning", "teaching", "education", "classroom", "academic", "teacher", "curriculum"},
    "Business & policy": {"company", "market", "policy", "organization", "industry", "cost", "economic", "business", "regulation"},
    "Environment & climate": {"climate", "environment", "emission", "energy", "water", "carbon", "sustainability", "ecosystem", "temperature"},
}

POSITIVE = {"improve", "improved", "increase", "increased", "benefit", "beneficial", "effective", "success", "positive", "significant", "strong", "support"}
NEGATIVE = {"decline", "decrease", "decreased", "failure", "risk", "limitation", "negative", "poor", "weak", "concern", "uncertain", "conflict"}
CLAIM_CUES = re.compile(r"\b(show(?:s|ed)?|find(?:s|ings)?|demonstrat(?:e|es|ed)|conclud(?:e|es|ed)|suggest(?:s|ed)|report(?:s|ed)|significant(?:ly)?|caus(?:e|es|ed)|lead(?:s|ing)? to)\b", re.I)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z]{3,}", clean_text(text).lower())


def _document_texts(documents: Iterable[dict[str, Any]]) -> dict[str, str]:
    return {str(doc["filename"]): clean_text(str(doc.get("text", ""))) for doc in documents}


def _sentence_matches(text: str, patterns: Iterable[str], limit: int = 3) -> list[str]:
    regex = re.compile("|".join(patterns), re.I)
    return [sentence for sentence in split_sentences(text) if regex.search(sentence)][:limit]


def analyze_document(filename: str, text: str, page_texts: list[str] | None = None) -> dict[str, Any]:
    """Analyze one document with local, provenance-friendly heuristics."""
    text = clean_text(text)
    words = _words(text)
    counts = Counter(words)
    keywords = extract_keywords(text, top_n=10)
    topic_scores = {
        topic: sum(counts[word] for word in terms if word in counts)
        for topic, terms in TOPIC_LEXICONS.items()
    }
    ranked_topics = sorted(topic_scores.items(), key=lambda item: item[1], reverse=True)
    topics = [topic for topic, score in ranked_topics if score > 0][:3] or ["General / uncategorized"]
    positive = sum(counts[word] for word in POSITIVE)
    negative = sum(counts[word] for word in NEGATIVE)
    total_sentiment = positive + negative
    if total_sentiment == 0 or abs(positive - negative) <= max(1, total_sentiment * 0.15):
        tone = "Neutral / balanced"
    elif positive > negative:
        tone = "Positive / optimistic"
    else:
        tone = "Critical / concerned"
    chunks = build_chunks(filename, page_texts or [text])
    return {
        "filename": filename,
        "word_count": len(words),
        "keywords": keywords,
        "topics": topics,
        "topic_scores": topic_scores,
        "sentiment": {"label": tone, "positive_terms": positive, "negative_terms": negative, "confidence": "Low (lexicon heuristic)"},
        "sections": extract_research_sections(text),
        "claims_needing_verification": extract_claims(text),
        "chunks": chunks,
        "analysis_label": "Local heuristic analysis (no external AI call)",
    }


def extract_research_sections(text: str) -> dict[str, list[str]]:
    """Extract likely objective/method/results/conclusion sentences by cue words."""
    return {
        "Research objective": _sentence_matches(text, [r"objective", r"aim(?:ed)?", r"purpose", r"we (?:ask|investigat|examin|explor)"]),
        "Methodology": _sentence_matches(text, [r"method", r"methodology", r"we (?:used|conducted|collected)", r"sample", r"participants", r"dataset"]),
        "Results": _sentence_matches(text, [r"result", r"findings?", r"found that", r"show(?:ed|s)", r"significant"]),
        "Conclusions": _sentence_matches(text, [r"conclu", r"implication", r"therefore", r"overall", r"suggest(?:ed|s)"]),
    }


def extract_claims(text: str, limit: int = 10) -> list[dict[str, str]]:
    """Return assertive sentences as review candidates, not fact-check verdicts."""
    claims = []
    for sentence in split_sentences(text):
        if CLAIM_CUES.search(sentence) and len(_words(sentence)) >= 7:
            claims.append({"claim": sentence, "status": "Needs human/source verification", "reason": "Contains an assertive result, causal, or conclusion cue."})
        if len(claims) >= limit:
            break
    return claims


def compare_analysis(analyses: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare two or more analyzed documents pairwise and across the corpus."""
    if len(analyses) < 2:
        return {"pairs": [], "shared_keywords": [], "cross_document_topics": {}, "differences": []}
    documents = [{"filename": item["filename"], "text": " ".join(chunk.text for chunk in item.get("chunks", []))} for item in analyses]
    all_words = [set(_words(doc["text"])) for doc in documents]
    shared = sorted(set.intersection(*all_words), key=lambda word: -sum(text.count(word) for text in [doc["text"].lower() for doc in documents]))[:20]
    topic_map = {topic: [item["filename"] for item in analyses if topic in item.get("topics", [])] for topic in TOPIC_LEXICONS}
    pairs = []
    for left, right in itertools.combinations(analyses, 2):
        pair = compare_documents(
            [chunk for item in analyses for chunk in item.get("chunks", [])],
            left["filename"], right["filename"],
        )
        pair.update({"left": left["filename"], "right": right["filename"]})
        pairs.append(pair)
    differences = []
    for item in analyses:
        unique_topics = [topic for topic in item.get("topics", []) if len(topic_map.get(topic, [])) == 1]
        if unique_topics:
            differences.append({"filename": item["filename"], "unique_topics": unique_topics, "tone": item["sentiment"]["label"]})
    return {"pairs": pairs, "shared_keywords": shared, "cross_document_topics": topic_map, "differences": differences}


def analyze_documents(documents: list[dict[str, Any]]) -> dict[str, Any]:
    """Public orchestration helper. Each document needs filename and text."""
    analyses = [analyze_document(doc["filename"], doc.get("text", ""), doc.get("page_texts")) for doc in documents]
    return {"documents": analyses, "comparison": compare_analysis(analyses), "analysis_label": "Local heuristic analysis (clear fallback; verify important findings)"}
