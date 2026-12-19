from __future__ import annotations

import hashlib

import streamlit as st

from modules.document_intelligence import ai_grounded_answer, build_chunks, retrieve_chunks
from modules.pdf_reader import MAX_PDF_BYTES

st.title("💬 Chat with your PDFs")
st.caption("Upload your documents, then ask questions naturally. Answers are grounded in the uploaded pages.")

if "pdf_chat_chunks" not in st.session_state:
    st.session_state.pdf_chat_chunks = []
if "pdf_chat_files" not in st.session_state:
    st.session_state.pdf_chat_files = []
if "pdf_chat_messages" not in st.session_state:
    st.session_state.pdf_chat_messages = []
if "pdf_chat_upload_signature" not in st.session_state:
    st.session_state.pdf_chat_upload_signature = ""

uploads = st.file_uploader(
    "Upload PDFs",
    type=["pdf"],
    accept_multiple_files=True,
    help="You can upload multiple PDFs. Maximum size is 50 MB per file.",
)

if not uploads:
    st.session_state.pdf_chat_chunks = []
    st.session_state.pdf_chat_files = []
    st.session_state.pdf_chat_messages = []
    st.session_state.pdf_chat_upload_signature = ""
    st.session_state.pdf_chat_answer_cache = {}
else:
    signature = hashlib.sha256(
        b"".join(uploaded.name.encode("utf-8") + str(uploaded.size).encode() + uploaded.getvalue() for uploaded in uploads)
    ).hexdigest()
    if signature != st.session_state.pdf_chat_upload_signature:
        chunks = []
        files = []
        errors = []
        scanned = []
        with st.spinner("Reading your PDFs..."):
            for uploaded in uploads:
                if uploaded.size > MAX_PDF_BYTES:
                    errors.append(f"{uploaded.name} is larger than 50 MB.")
                    continue
                try:
                    import fitz

                    document = fitz.open(stream=uploaded.getvalue(), filetype="pdf")
                    page_texts = [page.get_text() for page in document]
                    document.close()
                    new_chunks = build_chunks(uploaded.name, page_texts)
                    if not new_chunks:
                        scanned.append(uploaded.name)
                    chunks.extend(new_chunks)
                    files.append(uploaded.name)
                except Exception as exc:
                    errors.append(f"{uploaded.name}: {exc}")

        st.session_state.pdf_chat_chunks = chunks
        st.session_state.pdf_chat_files = files
        st.session_state.pdf_chat_upload_signature = signature
        st.session_state.pdf_chat_messages = []
        st.session_state.pdf_chat_answer_cache = {}

        for error in errors:
            st.error(error)
        for filename in scanned:
            st.warning(
                f"{filename} does not contain selectable text. It may be scanned; OCR is required before I can answer questions from it."
            )

chunks = st.session_state.pdf_chat_chunks
files = st.session_state.pdf_chat_files

if not chunks:
    st.info("Upload one or more PDFs above to start chatting.")
    st.stop()

# Build the retrieval index now (cached per upload) so the first question is fast.
try:
    retrieve_chunks(chunks, "document overview", top_k=1)
except Exception:
    pass

st.success(f"Ready to answer questions from {len(files)} PDF(s).")

for message in st.session_state.pdf_chat_messages:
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
            with st.expander("View sources"):
                for passage in message["passages"]:
                    st.markdown(f"**{passage['filename']} · page {passage['page']}**")
                    st.write(passage["text"])

if "pdf_chat_answer_cache" not in st.session_state:
    st.session_state.pdf_chat_answer_cache = {}

MAX_CACHED_ANSWERS = 40
SUGGESTED_PROMPTS = (
    "Summarize this document",
    "What are the key points?",
    "Explain the main conclusion",
)


def _answer_question(question: str) -> dict:
    """Answer with a session cache so repeated questions are instant."""
    cache_key = f"{st.session_state.pdf_chat_upload_signature}|{question.strip().lower()}"
    cache = st.session_state.pdf_chat_answer_cache
    if cache_key in cache:
        return cache[cache_key]
    retrieved = retrieve_chunks(chunks, question, top_k=5)
    result = ai_grounded_answer(question, retrieved, chunks)
    if len(cache) >= MAX_CACHED_ANSWERS:
        cache.clear()
    cache[cache_key] = result
    return result


st.caption("Quick questions:")
suggestion_cols = st.columns(len(SUGGESTED_PROMPTS))
suggested_question = None
for suggestion_col, prompt in zip(suggestion_cols, SUGGESTED_PROMPTS):
    with suggestion_col:
        if st.button(prompt, use_container_width=True, key=f"pdf_suggest_{prompt}"):
            suggested_question = prompt

question = st.chat_input("Ask anything about your PDFs...") or suggested_question

if question:
    try:
        with st.spinner("Thinking about your documents..."):
            result = _answer_question(question)
    except Exception as exc:
        st.error(f"Could not answer that question: {exc}")
        result = None

    if result is not None:
        st.session_state.pdf_chat_messages.append({"role": "user", "content": question})
        st.session_state.pdf_chat_messages.append(
            {
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
                "passages": result["passages"],
            }
        )
        st.rerun()

if st.session_state.pdf_chat_messages:
    if st.button("Clear chat", key="pdf_chat_clear"):
        st.session_state.pdf_chat_messages = []
        st.session_state.pdf_chat_answer_cache = {}
        st.rerun()
