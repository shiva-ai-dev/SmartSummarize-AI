import heapq
import math
import re
from collections import Counter

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

from modules.text_processor import (
    FALLBACK_STOPWORDS,
    calculate_compression_stats,
    clean_text,
    ensure_nltk_resources,
    get_text_stats,
    split_sentences,
)


LENGTH_PRESETS = {
    "Short": {"ratio": 0.20, "min_sentences": 2, "max_sentences": 4, "max_length": 130, "min_length": 30},
    "Medium": {"ratio": 0.35, "min_sentences": 3, "max_sentences": 7, "max_length": 250, "min_length": 60},
    "Detailed": {"ratio": 0.55, "min_sentences": 5, "max_sentences": 12, "max_length": 400, "min_length": 120},
}


def _get_english_stopwords() -> set[str]:
    ensure_nltk_resources()
    try:
        return set(stopwords.words("english"))
    except LookupError:
        return FALLBACK_STOPWORDS


def _tokenize_words(text: str) -> list[str]:
    try:
        tokens = word_tokenize(text.lower())
        return [t for t in tokens if t.isalpha()]
    except LookupError:
        return re.findall(r"\b[a-zA-Z]+\b", text.lower())


def extractive_summarize(text: str, length_mode: str = "Medium") -> dict:
    cleaned = clean_text(text)
    sentences = split_sentences(cleaned)
    original_stats = get_text_stats(cleaned)

    if len(sentences) <= 2:
        summary_text = cleaned
        summary_stats = get_text_stats(summary_text)
        compression = calculate_compression_stats(
            original_stats["word_count"], summary_stats["word_count"]
        )
        return {
            "summary": summary_text,
            "method": "Extractive (NLTK Frequency)",
            "length_mode": length_mode,
            "original_stats": original_stats,
            "summary_stats": summary_stats,
            "compression": compression,
        }

    stop_words = _get_english_stopwords()
    all_words = [w for w in _tokenize_words(cleaned) if w not in stop_words]

    preset = LENGTH_PRESETS.get(length_mode, LENGTH_PRESETS["Medium"])
    target_count = round(len(sentences) * preset["ratio"])
    target_count = max(preset["min_sentences"], min(target_count, preset["max_sentences"]))
    target_count = min(target_count, len(sentences) - 1)

    if not all_words:
        selected_sentences = sentences[:target_count]
    else:
        word_freq = Counter(all_words)
        max_freq = max(word_freq.values())
        normalized_freq = {word: count / max_freq for word, count in word_freq.items()}

        sentence_scores: list[tuple[float, int, str]] = []
        for idx, sentence in enumerate(sentences):
            sent_words = [w for w in _tokenize_words(sentence) if w not in stop_words]
            if not sent_words:
                continue

            raw_score = sum(normalized_freq.get(w, 0.0) for w in sent_words)
            balanced_score = raw_score / math.sqrt(len(sent_words))
            sentence_scores.append((balanced_score, idx, sentence))

        if not sentence_scores:
            selected_sentences = sentences[:target_count]
        else:
            top_items = heapq.nlargest(target_count, sentence_scores, key=lambda x: x[0])
            top_items.sort(key=lambda x: x[1])
            selected_sentences = [item[2] for item in top_items]

    summary_text = " ".join(selected_sentences)
    summary_stats = get_text_stats(summary_text)
    compression = calculate_compression_stats(
        original_stats["word_count"], summary_stats["word_count"]
    )

    return {
        "summary": summary_text,
        "method": "Extractive (NLTK Frequency)",
        "length_mode": length_mode,
        "original_stats": original_stats,
        "summary_stats": summary_stats,
        "compression": compression,
    }


def chunk_text_by_words(text: str, max_words_per_chunk: int = 800) -> list[str]:
    """Split long text into chunks of roughly max_words_per_chunk for transformer models."""
    words = text.split()
    if len(words) <= max_words_per_chunk:
        return [text]

    chunks = []
    for i in range(0, len(words), max_words_per_chunk):
        chunk_words = words[i:i + max_words_per_chunk]
        chunks.append(" ".join(chunk_words))
    return chunks


def abstractive_summarize(text: str, length_mode: str = "Medium") -> dict:
    """
    Generate abstractive summary using Hugging Face Transformer models (BART/T5).
    Includes intelligent chunking for long documents.
    """
    cleaned = clean_text(text)
    original_stats = get_text_stats(cleaned)
    preset = LENGTH_PRESETS.get(length_mode, LENGTH_PRESETS["Medium"])

    try:
        # Lazy import keeps extractive mode usable without torch/transformers.
        from models.model_loader import load_summarization_pipeline
        summarizer_pipeline, model_name = load_summarization_pipeline()
    except Exception:
        # Fall back to extractive summarization if model loading fails
        res = extractive_summarize(cleaned, length_mode)
        res["method"] = "Extractive (Fallback due to model error)"
        return res

    # Chunk text if it's very long (transformers have 1024 token limits)
    chunks = chunk_text_by_words(cleaned, max_words_per_chunk=700)
    chunk_summaries = []

    for chunk in chunks:
        if len(chunk.split()) < 25:
            chunk_summaries.append(chunk)
            continue
        try:
            # Calculate dynamic max/min lengths for chunk
            chunk_words = len(chunk.split())
            c_max = min(preset["max_length"], max(40, chunk_words // 2))
            c_min = min(preset["min_length"], max(20, chunk_words // 5))

            # Never request a minimum longer than the maximum on short chunks.
            c_min = min(c_min, max(8, c_max - 8))
            output = summarizer_pipeline(
                chunk,
                max_length=c_max,
                min_length=c_min,
                do_sample=False,
                truncation=True,
            )
            summary_part = output[0]["summary_text"].strip()
            chunk_summaries.append(summary_part)
        except Exception:
            # If a single chunk fails, fallback to extractive sentence selection for that chunk
            chunk_summary = extractive_summarize(chunk, length_mode)["summary"]
            chunk_summaries.append(chunk_summary)

    combined_summary = " ".join(chunk_summaries)

    # If we chunked multiple pieces, summarize the combined summary once more if still long
    if len(chunks) > 2 and len(combined_summary.split()) > preset["max_length"]:
        try:
            final_output = summarizer_pipeline(
                combined_summary,
                max_length=preset["max_length"],
                min_length=preset["min_length"],
                do_sample=False,
            )
            combined_summary = final_output[0]["summary_text"].strip()
        except Exception:
            pass

    summary_stats = get_text_stats(combined_summary)
    compression = calculate_compression_stats(
        original_stats["word_count"], summary_stats["word_count"]
    )

    return {
        "summary": combined_summary,
        "method": f"AI Transformer ({model_name})",
        "length_mode": length_mode,
        "original_stats": original_stats,
        "summary_stats": summary_stats,
        "compression": compression,
    }
