import re
import nltk

MIN_TEXT_WORDS = 20
MAX_TEXT_CHARS = 100_000

FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
    "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
    "to", "was", "were", "will", "with", "this", "they", "but", "or",
}

_NLTK_READY = False


def ensure_nltk_resources() -> None:
    global _NLTK_READY
    if _NLTK_READY:
        return
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
    ]
    for resource_path, package_name in resources:
        try:
            nltk.data.find(resource_path)
        except LookupError:
            try:
                nltk.download(package_name, quiet=True)
            except Exception:
                pass
    _NLTK_READY = True


def clean_text(text: str) -> str:
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def validate_text_input(
    text: str,
    min_words: int = MIN_TEXT_WORDS,
    max_chars: int = MAX_TEXT_CHARS,
) -> tuple[bool, str]:
    cleaned = clean_text(text)

    if not cleaned:
        return False, "Please enter or paste some text before generating a summary."

    if len(cleaned) > max_chars:
        return (
            False,
            f"Input is too long ({len(cleaned):,} characters). "
            f"Maximum allowed is {max_chars:,} characters.",
        )

    word_count = len(re.findall(r"\b\w+\b", cleaned))
    if word_count < min_words:
        return (
            False,
            f"Please provide at least {min_words} words for a meaningful summary "
            f"(currently {word_count} words).",
        )

    return True, ""


def split_sentences(text: str) -> list[str]:
    cleaned = clean_text(text)
    if not cleaned:
        return []

    ensure_nltk_resources()
    try:
        sentences = nltk.sent_tokenize(cleaned)
    except LookupError:
        sentences = re.split(r"(?<=[.!?])\s+", cleaned)

    return [s.strip() for s in sentences if s.strip()]


def get_text_stats(text: str) -> dict:
    cleaned = clean_text(text)
    if not cleaned:
        return {
            "word_count": 0,
            "char_count": 0,
            "sentence_count": 0,
            "reading_time_min": 0.0,
        }

    words = re.findall(r"\b\w+\b", cleaned)
    word_count = len(words)
    sentences = split_sentences(cleaned)

    return {
        "word_count": word_count,
        "char_count": len(cleaned),
        "sentence_count": len(sentences),
        "reading_time_min": round(word_count / 200, 1),
    }


def calculate_compression_stats(original_words: int, summary_words: int) -> dict:
    if original_words <= 0 or summary_words <= 0:
        return {"reduction_percent": 0.0, "compression_ratio": 0.0}

    reduction_percent = round(
        max(0.0, (1 - (summary_words / original_words)) * 100), 1
    )
    compression_ratio = round(original_words / summary_words, 2)

    return {
        "reduction_percent": reduction_percent,
        "compression_ratio": compression_ratio,
    }
