from __future__ import annotations

import hashlib
import os

import streamlit as st

from modules.groq_qa import (
    SourcePassage,
    QAResult,
    answer_question,
    build_or_get_vector_store,
    load_uploaded_document,
    answer_with_groq,
)

st.set_page_config(page_title="PDF Upload & Ask AI", page_icon="💬", layout="wide")

st.title("💬 PDF Upload & Ask AI")
st.caption("Upload a PDF, then ask questions. Answers are grounded in your document with page citations.")

# Session state defaults
for key, default in {
    "pdf_ask_upload_signature": "",
    "pdf_ask_chunks": [],
    "pdf_ask_file": "",
    "pdf_ask_full_text": "",
    "pdf_ask_messages": [],
    "pdf_ask_answer_cache": {},
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

MAX_PDF_BYTES = 50 * 1024 * 1024
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"],
    accept_multiple_files=False,
    help="Maximum supported size: 50MB. Ask questions about the document after uploading.",
    key="pdf_ask_ai_uploader",
)

if uploaded_file is None:
    defaults = {
        "pdf_ask_upload_signature": "",
        "pdf_ask_chunks": [],
        "pdf_ask_file": "",
        "pdf_ask_full_text": "",
        "pdf_ask_messages": [],
        "pdf_ask_answer_cache": {},
    }
    for key, value in defaults.items():
        st.session_state[key] = value
else:
    upload_signature = hashlib.sha256(
        uploaded_file.name.encode("utf-8")
        + str(uploaded_file.size).encode()
        + uploaded_file.getvalue()
    ).hexdigest()
    if st.session_state.pdf_ask_upload_signature != upload_signature:
        st.session_state.pdf_ask_upload_signature = upload_signature
        st.session_state.pdf_ask_file = uploaded_file.name
        st.session_state.pdf_ask_messages = []
        st.session_state.pdf_ask_answer_cache = {}

        with st.spinner("Reading PDF and building the search index..."):
            try:
                chunks, full_text = load_uploaded_document(uploaded_file)
                st.session_state.pdf_ask_chunks = chunks
                st.session_state.pdf_ask_full_text = full_text
            except Exception as exc:
                st.error(f"Could not read PDF: {exc}")
                st.session_state.pdf_ask_chunks = []
                st.session_state.pdf_ask_full_text = ""

chunks = st.session_state.pdf_ask_chunks
file_name = st.session_state.pdf_ask_file

if not chunks:
    st.info("Upload a PDF above to start asking questions.")
    st.stop()

# Lazy-build (or reuse) the FAISS vector store for this upload.
upload_signature = st.session_state.pdf_ask_upload_signature
try:
    vector_store = build_or_get_vector_store(chunks, upload_signature)
    st.success(f"Ready to answer questions from **{file_name}**.")
except Exception as exc:
    st.error(f"Could not build the document index: {exc}")
    st.stop()

# Render chat history
for message in st.session_state.pdf_ask_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption(
                "Sources: "
                + "; ".join(
                    f"{source['filename']} · page {source['page']}"
                    for source in message["sources"]
                )
            )
        if message.get("passages"):
            with st.expander("View source passages"):
                for passage in message["passages"]:
                    st.markdown(f"**{passage.filename} · page {passage.page}**")
                    st.write(passage.text)

MAX_CACHED_ANSWERS = 40
SUGGESTED_PROMPTS = (
    "Summarize this document",
    "What are the key points?",
    "Explain the main conclusion",
)


def _cached_answer(question: str) -> QAResult:
    cache_key = f"{upload_signature}|{question.strip().lower()}"
    cache = st.session_state.pdf_ask_answer_cache
    if cache_key in cache:
        return cache[cache_key]
    result = answer_question(
        question,
        vector_store,
        groq_api_key=os.getenv("GROQ_API_KEY"),
        model=GROQ_MODEL,
        top_k=5,
    )
    if len(cache) >= MAX_CACHED_ANSWERS:
        cache.clear()
    cache[cache_key] = result
    return result


st.caption("Quick questions:")
suggestion_cols = st.columns(len(SUGGESTED_PROMPTS))
suggested_question = None
for suggestion_col, prompt in zip(suggestion_cols, SUGGESTED_PROMPTS):
    with suggestion_col:
        if st.button(prompt, use_container_width=True, key=f"pdf_ask_suggest_{prompt}"):
            suggested_question = prompt

question = st.chat_input("Ask anything about your PDF...") or suggested_question

if question:
    try:
        with st.spinner("Finding relevant passages and drafting an answer..."):
            result = _cached_answer(question)
    except Exception as exc:
        st.error(f"Could not answer that question: {exc}")
        result = None

    if result is not None:
        st.session_state.pdf_ask_messages.append({"role": "user", "content": question})
        st.session_state.pdf_ask_messages.append(
            {
                "role": "assistant",
                "content": result.answer,
                "sources": result.sources,
                "passages": result.passages,
            }
        )
        st.rerun()

if st.session_state.pdf_ask_messages:
    if st.button("Clear chat", key="pdf_ask_clear"):
        st.session_state.pdf_ask_messages = []
        st.session_state.pdf_ask_answer_cache = {}
        st.rerun()
