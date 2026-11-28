import streamlit as st

from modules.summarizer import extractive_summarize, abstractive_summarize
from modules.text_processor import MAX_TEXT_CHARS, get_text_stats, validate_text_input
from modules.keyword_extractor import extract_keywords
from modules.export_manager import export_summary_to_pdf
from database.db import save_summary

SAMPLE_ARTICLE = """Artificial Intelligence (AI) is rapidly transforming how organizations process and understand vast amounts of written information. Every day, researchers, students, and business professionals encounter lengthy reports, academic papers, and news articles that require significant time to read thoroughly.

Automatic text summarization addresses this challenge by condensing long documents into concise, readable overviews while preserving the core facts and key arguments. Modern summarization systems generally follow one of two approaches: extractive summarization or abstractive summarization.

Extractive summarization identifies the most informative sentences directly from the source text using statistical or graph-based scoring methods. Because it selects existing sentences verbatim, it avoids inventing false facts and runs very quickly on standard hardware.

Abstractive summarization, powered by deep learning Transformer models such as BART and T5, reads the entire context and generates new sentences that paraphrase the main ideas. While abstractive models produce more natural, human-like summaries, they require careful token-limit management and chunking strategies for long documents.

Combining clean text preprocessing, intelligent chunking, and keyword extraction allows modern AI platforms to turn overwhelming documents into actionable insights within seconds."""


def _load_sample() -> None:
    st.session_state.text_input_area = SAMPLE_ARTICLE


def _clear_text() -> None:
    st.session_state.text_input_area = ""
    st.session_state.pop("text_summary_result", None)


st.title("📝 Text Summarizer")
st.write("Paste any article, essay, or notes below to generate an AI or extractive summary.")

if "text_input_area" not in st.session_state:
    st.session_state.text_input_area = ""

btn_col1, btn_col2, _ = st.columns([1.5, 1, 5])
with btn_col1:
    st.button("📄 Load Sample Text", on_click=_load_sample, use_container_width=True, key="text_load_sample")
with btn_col2:
    st.button("🗑️ Clear", on_click=_clear_text, use_container_width=True, key="text_clear")

user_text = st.text_area(
    "Input Text",
    key="text_input_area",
    height=220,
    max_chars=MAX_TEXT_CHARS,
    placeholder="Paste your text here (minimum 20 words)...",
)

live_stats = get_text_stats(user_text)
st.caption(
    f"Current input: **{live_stats['word_count']:,} words** • "
    f"**{live_stats['sentence_count']} sentences** • "
    f"**{live_stats['char_count']:,} / {MAX_TEXT_CHARS:,} characters**"
)

col_engine, col_opt, col_btn = st.columns([2, 2, 1.5])
with col_engine:
    engine_choice = st.selectbox(
        "Summarization Engine",
        options=["AI Transformer (BART / T5)", "Fast Extractive (NLTK)"],
        index=0,
    )

with col_opt:
    length_mode = st.radio(
        "Summary Length",
        options=["Short", "Medium", "Detailed"],
        index=1,
        horizontal=True,
    )

with col_btn:
    st.write("")
    summarize_clicked = st.button(
        "✨ Generate Summary",
        type="primary",
        use_container_width=True,
        key="text_generate_summary",
    )

if summarize_clicked:
    is_valid, error_msg = validate_text_input(user_text)
    if not is_valid:
        st.error(error_msg)
    else:
        spinner_text = (
            "🤖 Loading AI Transformer model and generating summary..."
            if "AI" in engine_choice
            else "Analyzing sentences and generating extractive summary..."
        )
        with st.spinner(spinner_text):
            if "AI" in engine_choice:
                result = abstractive_summarize(user_text, length_mode=length_mode)
            else:
                result = extractive_summarize(user_text, length_mode=length_mode)

            keywords = extract_keywords(user_text, top_n=6)

            # Save to SQLite database history
            save_summary(
                source_type="Text",
                title="Text Summary",
                original_text=user_text,
                summary_text=result["summary"],
                method=result["method"],
                length_mode=result["length_mode"],
                original_words=result["original_stats"]["word_count"],
                summary_words=result["summary_stats"]["word_count"],
                reduction_percent=result["compression"]["reduction_percent"],
            )

            st.session_state.text_summary_result = {
                "original_text": user_text,
                "keywords": keywords,
                **result,
            }
        st.success("Summary generated and saved to history!")

if "text_summary_result" in st.session_state:
    res = st.session_state.text_summary_result
    orig = res["original_stats"]
    summ = res["summary_stats"]
    comp = res["compression"]

    st.divider()
    st.subheader("📊 Summary Metrics & Analysis")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Original Words", f"{orig['word_count']:,}")
    m2.metric("Summary Words", f"{summ['word_count']:,}")
    m3.metric("Size Reduction", f"{comp['reduction_percent']}%")
    m4.metric("Compression Ratio", f"{comp['compression_ratio']}x")

    st.caption(
        f"Engine: **{res['method']}** • Length Preset: **{res['length_mode']}** • "
        f"Estimated reading time reduced from **{orig['reading_time_min']} min** "
        f"to **{summ['reading_time_min']} min**."
    )

    if res.get("keywords"):
        st.markdown("**🏷️ Top Extracted Keywords:**")
        kw_html = " ".join(
            [f"<span style='background-color:#e0f2fe; color:#0369a1; padding:4px 10px; border-radius:15px; font-size:0.85rem; margin-right:6px; display:inline-block; margin-bottom:6px;'>{kw} ({count})</span>" for kw, count in res["keywords"]]
        )
        st.markdown(kw_html, unsafe_allow_html=True)

    st.markdown("")
    out_col, orig_col = st.columns(2)

    with out_col:
        with st.container(border=True):
            st.markdown("### ✨ Generated Summary")
            st.write(res["summary"])

            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    label="⬇️ TXT",
                    data=res["summary"],
                    file_name="smartsummarize_summary.txt",
                    mime="text/plain",
                    use_container_width=True,
                    key="text_download_txt",
                )
            with dl_col2:
                pdf_bytes = export_summary_to_pdf(
                    res["summary"],
                    metadata={
                        "source_type": "Text",
                        "method": res["method"],
                        "timestamp": "Just now",
                    },
                )
                st.download_button(
                    label="⬇️ PDF",
                    data=pdf_bytes,
                    file_name="smartsummarize_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key="text_download_pdf",
                )

    with orig_col:
        with st.container(border=True):
            st.markdown("### 📄 Original Text")
            st.write(res["original_text"])

    with st.expander("📋 Copy-Friendly Summary Box"):
        st.code(res["summary"], language=None)
