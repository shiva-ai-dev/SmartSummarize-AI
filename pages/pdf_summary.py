import streamlit as st

from modules.pdf_reader import extract_text_from_pdf
from modules.summarizer import abstractive_summarize, extractive_summarize
from modules.text_processor import get_text_stats, validate_text_input
from modules.keyword_extractor import extract_keywords
from modules.export_manager import export_summary_to_pdf
from modules.document_intelligence import (
    ai_grounded_answer,
    build_chunks,
    retrieve_chunks,
)
from database.db import save_summary

st.title("📄 PDF Document Summarizer")
st.write("Upload a PDF report, research paper, or document to extract and summarize its contents.")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"],
    help="Maximum supported size: 50MB. Scanned image-only PDFs require OCR.",
    key="pdf_summary_uploader",
)

if uploaded_file is None:
    for state_key in ("pdf_summary_upload_signature", "pdf_question_chunks", "pdf_question_file", "pdf_topic_answer", "pdf_summary_result"):
        st.session_state.pop(state_key, None)
else:
    upload_signature = __import__("hashlib").sha256(
        uploaded_file.name.encode("utf-8") + str(uploaded_file.size).encode() + uploaded_file.getvalue()
    ).hexdigest()
    if st.session_state.get("pdf_summary_upload_signature") != upload_signature:
        for state_key in ("pdf_topic_answer", "pdf_summary_result", "pdf_question_chunks", "pdf_question_file"):
            st.session_state.pop(state_key, None)
        st.session_state.pdf_summary_upload_signature = upload_signature

if uploaded_file is not None:
    with st.spinner("Extracting text from PDF pages..."):
        try:
            full_text, metadata, page_texts = extract_text_from_pdf(uploaded_file)
        except Exception as e:
            st.error(str(e))
            full_text = ""
            metadata = {}

    if full_text:
        st.success(
            f"Successfully extracted **{metadata['page_count']} pages** "
            f"({get_text_stats(full_text)['word_count']:,} words)."
        )

        if metadata.get("is_scanned"):
            st.warning(
                "⚠️ **Scanned PDF Warning:** This document appears to contain scanned images "
                "rather than selectable text. The extracted word count is very low. "
                "Optical Character Recognition (OCR) is required for scanned PDFs."
            )

        with st.expander("📖 Preview Extracted Document Text"):
            st.write(full_text[:3000] + ("..." if len(full_text) > 3000 else ""))

        # Keep the uploaded document available for focused, page-cited questions.
        st.session_state.pdf_question_chunks = build_chunks(uploaded_file.name, page_texts)
        st.session_state.pdf_question_file = uploaded_file.name
        st.divider()
        st.subheader("💬 Ask about a particular topic")
        st.caption("Ask for an explanation, summary, key points, or details from this PDF. Answers include page references.")
        topic_question = st.text_area(
            "Your question",
            placeholder="Explain the methodology in simple language, or summarize the chapter about ...",
            key="pdf_topic_question",
        )
        topic_style = st.selectbox(
            "Answer style",
            ["Direct answer", "Explain simply", "Key points"],
            key="pdf_topic_style",
        )
        if st.button("🔎 Explain / Summarize Topic", type="primary", key="ask_pdf_topic"):
            if not topic_question.strip():
                st.warning("Please enter a topic or question first.")
            else:
                try:
                    with st.spinner("Finding the relevant pages and preparing an answer..."):
                        relevant = retrieve_chunks(st.session_state.pdf_question_chunks, topic_question, top_k=6)
                        answer = ai_grounded_answer(
                            topic_question, relevant, st.session_state.pdf_question_chunks,
                            answer_style=topic_style,
                        )
                    st.session_state.pdf_topic_answer = answer
                except Exception as exc:
                    st.error(f"Could not answer that PDF question: {exc}")

        if st.session_state.get("pdf_topic_answer"):
            answer = st.session_state.pdf_topic_answer
            st.markdown("### ✅ Answer from your PDF")
            st.write(answer["answer"])
            if answer.get("sources"):
                st.caption("Sources: " + "; ".join(
                    f"{source['filename']} · page {source['page']}"
                    for source in answer["sources"]
                ))
            if answer.get("passages"):
                with st.expander("View relevant passages"):
                    for passage in answer["passages"]:
                        st.markdown(f"**{passage['filename']} · page {passage['page']}**")
                        st.write(passage["text"])

        col_engine, col_opt, col_btn = st.columns([2, 2, 1.5])
        with col_engine:
            engine_choice = st.selectbox(
                "Summarization Engine",
                options=["AI Transformer (BART / T5)", "Fast Extractive (NLTK)"],
                index=0,
                key="pdf_engine",
            )
        with col_opt:
            length_mode = st.radio(
                "Summary Length",
                options=["Short", "Medium", "Detailed"],
                index=1,
                horizontal=True,
                key="pdf_length",
            )
        with col_btn:
            st.write("")
            summarize_pdf_clicked = st.button(
                "✨ Summarize PDF",
                type="primary",
                use_container_width=True,
                key="pdf_summarize_button",
            )

        if summarize_pdf_clicked:
            is_valid, error_msg = validate_text_input(full_text, min_words=15)
            if not is_valid:
                st.error(error_msg)
            else:
                try:
                    with st.spinner("Summarizing document chunks..."):
                        if "AI" in engine_choice:
                            result = abstractive_summarize(full_text, length_mode=length_mode)
                        else:
                            result = extractive_summarize(full_text, length_mode=length_mode)
                        keywords = extract_keywords(full_text, top_n=6)
                        pdf_title = metadata.get("title") or uploaded_file.name
                        save_summary(
                            source_type="PDF", title=pdf_title, original_text=full_text,
                            summary_text=result["summary"], method=result["method"],
                            length_mode=result["length_mode"],
                            original_words=result["original_stats"]["word_count"],
                            summary_words=result["summary_stats"]["word_count"],
                            reduction_percent=result["compression"]["reduction_percent"],
                        )
                        st.session_state.pdf_summary_result = {
                            "original_text": full_text, "file_name": uploaded_file.name,
                            "keywords": keywords, "upload_signature": upload_signature, **result,
                        }
                    st.success("PDF summary generated and saved to history!")
                except Exception as exc:
                    st.error(f"Could not generate the PDF summary: {exc}")

if "pdf_summary_result" in st.session_state:
    res = st.session_state.pdf_summary_result
    orig = res["original_stats"]
    summ = res["summary_stats"]
    comp = res["compression"]

    st.divider()
    st.subheader("📊 PDF Summary Metrics")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Original Words", f"{orig['word_count']:,}")
    m2.metric("Summary Words", f"{summ['word_count']:,}")
    m3.metric("Size Reduction", f"{comp['reduction_percent']}%")
    m4.metric("Compression Ratio", f"{comp['compression_ratio']}x")

    if res.get("keywords"):
        st.markdown("**🏷️ Document Key Topics:**")
        kw_html = " ".join(
            [f"<span style='background-color:#e0f2fe; color:#0369a1; padding:4px 10px; border-radius:15px; font-size:0.85rem; margin-right:6px; display:inline-block; margin-bottom:6px;'>{kw} ({count})</span>" for kw, count in res["keywords"]]
        )
        st.markdown(kw_html, unsafe_allow_html=True)

    st.markdown("")
    out_col, orig_col = st.columns(2)

    with out_col:
        with st.container(border=True):
            st.markdown(f"### ✨ Summary: {res['file_name']}")
            st.write(res["summary"])

            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    label="⬇️ TXT",
                    data=res["summary"],
                    file_name="pdf_summary.txt",
                    mime="text/plain",
                    use_container_width=True,
                    key="pdf_summary_txt_download",
                )
            with dl_col2:
                pdf_bytes = export_summary_to_pdf(
                    res["summary"],
                    metadata={
                        "source_type": f"PDF ({res['file_name']})",
                        "method": res["method"],
                        "timestamp": "Just now",
                    },
                )
                st.download_button(
                    label="⬇️ PDF",
                    data=pdf_bytes,
                    file_name="pdf_summary_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key="pdf_summary_pdf_download",
                )

    with orig_col:
        with st.container(border=True):
            st.markdown("### 📄 Extracted Full Text")
            st.write(res["original_text"])
