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

MAX_REDUNDANCY_OVERLAP = 0.6
TRANSFORMER_BATCH_SIZE = 4
MIN_CHUNK_WORDS = 25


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


def _normalize_sentence(sentence: str) -> str:
    return re.sub(r"\W+", " ", sentence.lower()).strip()


def _dedupe_sentences(sentences: list[str]) -> list[str]:
    """Drop repeated sentences (common when chunk summaries overlap)."""
    seen: set[str] = set()
    unique: list[str] = []
    for sentence in sentences:
        key = _normalize_sentence(sentence)
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(sentence)
    return unique


def _select_redundancy_aware(
    scored: list[tuple[float, int, str, set[str]]], target_count: int
) -> list[str]:
    """Pick high-scoring sentences while suppressing near-duplicate wording."""
    ranked = sorted(scored, key=lambda item: item[0], reverse=True)
    chosen: list[tuple[float, int, str, set[str]]] = []
    for candidate in ranked:
        if len(chosen) >= target_count:
            break
        words = candidate[3]
        too_similar = False
        for picked in chosen:
            picked_words = picked[3]
            union = len(words | picked_words)
            if union and len(words & picked_words) / union > MAX_REDUNDANCY_OVERLAP:
                too_similar = True
                break
        if not too_similar:
            chosen.append(candidate)

    # Backfill if redundancy filtering removed too many candidates.
    if len(chosen) < target_count:
        picked_indices = {item[1] for item in chosen}
        for candidate in ranked:
            if len(chosen) >= target_count:
                break
            if candidate[1] not in picked_indices:
                chosen.append(candidate)
                picked_indices.add(candidate[1])

    chosen.sort(key=lambda item: item[1])
    return [item[2] for item in chosen]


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
        summary_text = " ".join(sentences[:target_count])
    else:
        word_freq = Counter(all_words)
        max_freq = max(word_freq.values())
        normalized_freq = {word: count / max_freq for word, count in word_freq.items()}

        sentence_scores: list[tuple[float, int, str, set[str]]] = []
        for idx, sentence in enumerate(sentences):
            sent_words = [w for w in _tokenize_words(sentence) if w not in stop_words]
            if not sent_words:
                continue

            raw_score = sum(normalized_freq.get(w, 0.0) for w in sent_words)
            balanced_score = raw_score / math.sqrt(len(sent_words))
            # Lead sentences usually carry the topic; a modest boost improves
            # summaries without overriding clear mid-document evidence.
            if idx < 2:
                balanced_score *= 1.08
            sentence_scores.append((balanced_score, idx, sentence, set(sent_words)))

        if not sentence_scores:
            summary_text = " ".join(sentences[:target_count])
        else:
            selected_sentences = _select_redundancy_aware(sentence_scores, target_count)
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


def _bounded_lengths(max_length: int, min_length: int) -> tuple[int, int]:
    """Keep the generation window valid for short chunks and short presets."""
    safe_max = max(20, max_length)
    safe_min = min(min_length, max(6, safe_max - 8))
    return safe_max, safe_min


def _summarize_chunks(
    summarizer_pipeline,
    chunks: list[str],
    preset: dict,
    length_mode: str,
) -> list[str]:
    """Summarize chunks with one batched pipeline call, then fall back safely.

    A single batched call reuses the tokenizer/model setup across chunks, which is
    significantly faster than one pipeline invocation per chunk on CPU.
    """
    summaries: list[str] = [chunk if len(chunk.split()) < MIN_CHUNK_WORDS else "" for chunk in chunks]
    long_items = [(index, chunk) for index, chunk in enumerate(chunks) if len(chunk.split()) >= MIN_CHUNK_WORDS]
    if not long_items:
        return summaries

    c_max, c_min = _bounded_lengths(preset["max_length"], preset["min_length"])
    inputs = [chunk for _, chunk in long_items]

    try:
        outputs = summarizer_pipeline(
            inputs,
            max_length=c_max,
            min_length=c_min,
            do_sample=False,
            truncation=True,
            batch_size=TRANSFORMER_BATCH_SIZE,
        )
        for (index, _), output in zip(long_items, outputs):
            summaries[index] = output["summary_text"].strip()
        return summaries
    except Exception:
        pass

    # Batched generation can fail on memory-constrained machines; degrade to
    # per-chunk calls and finally to extractive selection.
    for index, chunk in long_items:
        try:
            output = summarizer_pipeline(
                chunk,
                max_length=c_max,
                min_length=c_min,
                do_sample=False,
                truncation=True,
            )
            summaries[index] = output[0]["summary_text"].strip()
        except Exception:
            summaries[index] = extractive_summarize(chunk, length_mode)["summary"]
    return summaries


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
    chunk_summaries = _summarize_chunks(summarizer_pipeline, chunks, preset, length_mode)

    # Remove duplicated sentences that often appear when chunks overlap.
    deduped = _dedupe_sentences([part.strip() for part in chunk_summaries if part.strip()])
    combined_summary = " ".join(deduped)

    if len(chunks) > 2 and len(combined_summary.split()) > preset["max_length"]:
        final_max, final_min = _bounded_lengths(preset["max_length"], preset["min_length"])
        try:
            final_output = summarizer_pipeline(
                combined_summary,
                max_length=final_max,
                min_length=final_min,
                do_sample=False,
                truncation=True,
            )
            reduced = final_output[0]["summary_text"].strip()
            if reduced:
                combined_summary = reduced
        except Exception:
            # Keep the merged chunk summaries if the reduce pass cannot run,
            # but trim to the preset length so the UI contract still holds.
            if len(combined_summary.split()) > final_max:
                combined_summary = extractive_summarize(combined_summary, length_mode)["summary"]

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
