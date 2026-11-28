"""Streamlit UI for multi-PDF advanced analysis."""
import streamlit as st

from modules.advanced_document_analysis import analyze_documents
from modules.pdf_reader import extract_text_from_pdf

st.title("🔬 Advanced PDF Analysis")
st.write("Compare two or more PDFs for overlap, differences, research structure, tone, and claims to review.")
st.info("Analysis uses the existing document-intelligence and keyword extraction modules with local heuristics. Labels marked heuristic are not fact-checks or clinical/legal advice.")

uploads = st.file_uploader("Upload 2 or more PDF documents", type=["pdf"], accept_multiple_files=True, key="advanced_analysis_uploader")
analysis_signature = ""
if uploads:
    import hashlib
    analysis_signature = hashlib.sha256(
        b"".join(file.name.encode("utf-8") + str(file.size).encode() + file.getvalue() for file in uploads)
    ).hexdigest()
if st.session_state.get("advanced_analysis_signature") != analysis_signature:
    st.session_state.advanced_analysis = None
    st.session_state.advanced_analysis_signature = analysis_signature
run = st.button("Analyze documents", type="primary", disabled=len(uploads or []) < 2, key="advanced_analysis_run")

if run and uploads:
    documents = []
    errors = []
    with st.spinner("Extracting pages and comparing documents..."):
        for uploaded in uploads:
            try:
                text, metadata, page_texts = extract_text_from_pdf(uploaded)
                if text.strip():
                    documents.append({"filename": uploaded.name, "text": text, "page_texts": page_texts, "metadata": metadata})
                else:
                    errors.append(f"{uploaded.name}: no selectable text found (OCR may be required).")
            except Exception as exc:
                errors.append(f"{uploaded.name}: {exc}")
        if len(documents) >= 2:
            try:
                st.session_state.advanced_analysis = analyze_documents(documents)
            except Exception as exc:
                st.session_state.advanced_analysis = None
                st.error(f"Could not analyze the documents: {exc}")
        else:
            st.session_state.advanced_analysis = None
            st.warning("At least two readable PDF documents are required for comparison.")
    for error in errors:
        st.warning(error)

result = st.session_state.get("advanced_analysis")
if result:
    st.caption(result["analysis_label"])
    analyses = result["documents"]
    comparison = result["comparison"]

    st.subheader("Comparison overview")
    for pair in comparison["pairs"]:
        st.metric(f"Similarity: {pair['left']} ↔ {pair['right']}", f"{pair['similarity_percent']}%")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"**Shared topics / terms** ({pair['left']} + {pair['right']})")
            st.write(", ".join(pair["shared_topics"]) or "No strong overlap detected.")
            st.markdown(f"**Unique to {pair['left']}**")
            st.write(", ".join(pair["unique_left"]) or "None detected.")
        with c2:
            st.markdown(f"**Unique to {pair['right']}**")
            st.write(", ".join(pair["unique_right"]) or "None detected.")

    st.markdown("**Keywords shared across all uploaded documents**")
    st.write(", ".join(comparison["shared_keywords"]) or "No shared keywords detected.")

    st.subheader("Per-document findings")
    tabs = st.tabs([item["filename"] for item in analyses])
    for tab, item in zip(tabs, analyses):
        with tab:
            st.caption(f"{item['analysis_label']} · {item['word_count']:,} words")
            st.markdown("**Keywords**")
            st.write(", ".join(f"{word} ({count})" for word, count in item["keywords"]) or "None")
            st.markdown("**Topic categories**")
            st.write(", ".join(item["topics"]))
            sentiment = item["sentiment"]
            st.markdown("**Sentiment / tone**")
            st.write(f"{sentiment['label']} — {sentiment['confidence']} ({sentiment['positive_terms']} positive vs {sentiment['negative_terms']} negative cues)")

            st.markdown("**Research structure extraction**")
            for section, sentences in item["sections"].items():
                with st.expander(section):
                    if sentences:
                        for sentence in sentences:
                            st.write(f"• {sentence}")
                    else:
                        st.caption("No matching cue sentences found by the local heuristic.")

            st.markdown("**Claims needing verification**")
            if item["claims_needing_verification"]:
                for claim in item["claims_needing_verification"]:
                    st.warning(claim["claim"])
                    st.caption(claim["status"] + " — " + claim["reason"])
            else:
                st.caption("No assertive claim cues detected. This does not prove the document has no claims.")

    st.subheader("Cross-document differences")
    if comparison["differences"]:
        for difference in comparison["differences"]:
            st.write(f"**{difference['filename']}**: unique topic categories — {', '.join(difference['unique_topics'])}; tone — {difference['tone']}")
    else:
        st.caption("No document-specific topic differences detected.")
