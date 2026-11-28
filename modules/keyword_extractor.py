import re
from collections import Counter
import nltk
from nltk.corpus import stopwords
from modules.text_processor import ensure_nltk_resources, clean_text


def extract_keywords(text: str, top_n: int = 8) -> list[tuple[str, int]]:
    """
    Extract top N meaningful keywords and phrases from text using frequency analysis.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return []

    ensure_nltk_resources()
    try:
        stop_words = set(stopwords.words("english"))
    except LookupError:
        stop_words = {"the", "a", "an", "and", "is", "in", "it", "to", "of", "for", "on", "with"}

    # Add extra common noise words
    extra_stops = {"said", "mr", "mrs", "one", "two", "also", "would", "could", "their", "they", "this", "that"}
    stop_words.update(extra_stops)

    # Tokenize words
    words = re.findall(r"\b[a-zA-Z]{3,}\b", cleaned.lower())
    filtered_words = [w for w in words if w not in stop_words]

    if not filtered_words:
        return []

    word_counts = Counter(filtered_words)
    return word_counts.most_common(top_n)
