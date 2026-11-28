from __future__ import annotations

import streamlit as st

DEFAULT_MODEL_NAME = "sshleifer/distilbart-cnn-6-6"
FALLBACK_MODEL_NAME = "t5-small"


@st.cache_resource(show_spinner=False)
def load_summarization_pipeline(model_name: str = DEFAULT_MODEL_NAME):
    """Load and cache a CPU-friendly summarization pipeline lazily."""
    try:
        import torch
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError(
            "AI dependencies are not installed. Install transformers and torch, "
            "or choose Fast Extractive (NLTK)."
        ) from exc

    device = 0 if torch.cuda.is_available() else -1
    errors: list[str] = []
    for candidate in (model_name, FALLBACK_MODEL_NAME):
        try:
            summarizer = pipeline(
                "summarization",
                model=candidate,
                device=device,
                framework="pt",
            )
            return summarizer, candidate
        except Exception as exc:  # try the smaller fallback model
            errors.append(f"{candidate}: {exc}")

    raise RuntimeError(
        "No summarization model could be loaded. Check your internet connection, "
        "available memory, and Hugging Face access. " + " | ".join(errors)
    )
