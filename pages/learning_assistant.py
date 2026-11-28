"""Streamlit learning assistant page for page-cited PDF study materials."""
from __future__ import annotations

import hashlib

import streamlit as st

from modules.document_intelligence import build_chunks
from modules.learning_assistant import generate_learning_material
from modules.pdf_reader import MAX_PDF_BYTES

st.title("Learning Assistant")
st.caption("Turn uploaded PDF chunks into exam-ready materials. Every item stays grounded in a page citation.")

uploads = st.file_uploader("Upload one or more PDFs", type=["pdf"], accept_multiple_files=True)
mode = st.selectbox(
    "Material type",
    [
        "Exam notes", "Executive summary", "Structured notes", "MCQs",
        "2-mark questions", "5-mark questions", "10-mark questions", "Flashcards",
        "Practice test", "Chapter material", "Revision material", "Simple explanations",
    ],
)
query = st.text_input("Optional focus", placeholder="e.g. photosynthesis, key risks, chapter 3")
count = st.slider("Number of items", 3, 12, 6)
generate = st.button("Generate learning material", type="primary", use_container_width=True, key="learning_generate")

if "learning_signature" not in st.session_state:
    st.session_state.learning_signature = ""
if "learning_chunks" not in st.session_state:
    st.session_state.learning_chunks = []
if "learning_result" not in st.session_state:
    st.session_state.learning_result = None

if not uploads:
    st.session_state.learning_chunks = []
    st.session_state.learning_result = None
    st.session_state.learning_signature = ""
else:
    signature = hashlib.sha256(
        b"".join(file.name.encode("utf-8") + str(file.size).encode() + file.getvalue() for file in uploads)
    ).hexdigest()
    if signature != st.session_state.learning_signature:
        chunks = []
        errors = []
        scanned = []
        with st.spinner("Extracting page-aware PDF chunks..."):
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
                except Exception as exc:
                    errors.append(f"{uploaded.name}: {exc}")
        st.session_state.learning_chunks = chunks
        st.session_state.learning_signature = signature
        st.session_state.learning_result = None
        for error in errors:
            st.error(error)
        for filename in scanned:
            st.warning(f"{filename} has no selectable text. OCR is needed before it can support study materials.")

chunks = st.session_state.learning_chunks
if not chunks:
    st.info("Upload a text-based PDF to begin.")
    st.stop()

st.success(f"Loaded {len(chunks)} chunks from {len({chunk.filename for chunk in chunks})} document(s).")
if generate:
    try:
        with st.spinner("Selecting grounded evidence..."):
            st.session_state.learning_result = generate_learning_material(mode, chunks, query, count)
    except Exception as exc:
        st.session_state.learning_result = None
        st.error(f"Could not generate learning material: {exc}")

result = st.session_state.learning_result
if result:
    st.divider()
    st.subheader(result["title"])
    if not result.get("supported"):
        st.warning("There is not enough readable evidence for this request.")
    for section in result["sections"]:
        st.markdown(f"### {section['heading']}")
        for item in section["items"]:
            if "front" in item:
                with st.container(border=True):
                    st.markdown(f"**Front:** {item['front']}")
                    st.markdown(f"**Back:** {item['back']} {item['citation']}")
            elif "question" in item:
                with st.container(border=True):
                    st.markdown(f"**{item['question']}**")
                    if item.get("options"):
                        for number, option in enumerate(item["options"], 1):
                            st.write(f"{number}. {option}")
                        with st.expander("Show answer"):
                            st.write(item["answer"])
                    else:
                        with st.expander("Show answer points"):
                            st.write("; ".join(item.get("answer_points", [item.get("answer", "")])) )
                    st.caption(item["citation"])
            else:
                st.markdown(f"- {item['text']} {item['citation']}")

    with st.expander("Sources used"):
        for source in result["sources"]:
            st.write(f"{source['filename']} · page {source['page']}")
