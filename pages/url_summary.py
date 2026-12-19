import streamlit as st

from modules.url_reader import extract_article
from modules.summarizer import abstractive_summarize, extractive_summarize
from modules.text_processor import get_text_stats, validate_text_input
from modules.keyword_extractor import extract_keywords
from modules.export_manager import export_summary_to_pdf
from database.db import save_summary

st.title("🌐 Website URL Summarizer")
st.write("Paste any news article, blog post, or documentation URL to extract and summarize its content.")


@st.cache_data(ttl=900, show_spinner=False)
def _load_article(url: str) -> dict:
    """Cache scraped articles for 15 minutes so reruns and repeats are instant."""
    return extract_article(url).to_dict()


url_input = st.text_input(
    "Article URL",
    placeholder="https://example.com/article-to-summarize",
    key="url_input",
)

col_engine, col_opt, col_btn = st.columns([2, 2, 1.5])
with col_engine:
    engine_choice = st.selectbox(
        "Summarization Engine",
        options=["AI Transformer (BART / T5)", "Fast Extractive (NLTK)"],
        index=0,
        key="url_engine",
    )
with col_opt:
    length_mode = st.radio(
        "Summary Length",
        options=["Short", "Medium", "Detailed"],
        index=1,
        horizontal=True,
        key="url_length",
    )
with col_btn:
    st.write("")
    summarize_url_clicked = st.button(
        "✨ Summarize URL",
        type="primary",
        use_container_width=True,
        key="url_summarize_button",
    )

force_refresh = st.checkbox(
    "Re-fetch page content (ignore the 15-minute cache)",
    key="url_force_refresh",
)

if summarize_url_clicked:
    if not url_input.strip():
        st.error("Please enter a valid website URL.")
    else:
        result_identity = f"{url_input.strip()}|{engine_choice}|{length_mode}"
        existing = st.session_state.get("url_summary_result")

        if existing and existing.get("result_identity") == result_identity and not force_refresh:
            st.info("Showing the earlier result for this URL and settings. Change the engine or length to regenerate.")
        else:
            article = None
            with st.spinner("Fetching and cleaning article content from URL..."):
                try:
                    if force_refresh:
                        _load_article.clear()
                    article = _load_article(url_input)
                except Exception as e:
                    st.error(str(e))

            if article:
                is_valid, error_msg = validate_text_input(article["text"], min_words=20)
                if not is_valid:
                    st.error(error_msg)
                else:
                    with st.spinner("Generating article summary..."):
                        if "AI" in engine_choice:
                            result = abstractive_summarize(article["text"], length_mode=length_mode)
                        else:
                            result = extractive_summarize(article["text"], length_mode=length_mode)

                        keywords = extract_keywords(article["text"], top_n=6)

                        save_summary(
                            source_type="URL",
                            title=article["title"],
                            original_text=article["text"],
                            summary_text=result["summary"],
                            method=result["method"],
                            length_mode=result["length_mode"],
                            original_words=result["original_stats"]["word_count"],
                            summary_words=result["summary_stats"]["word_count"],
                            reduction_percent=result["compression"]["reduction_percent"],
                        )

                        st.session_state.url_summary_result = {
                            "result_identity": result_identity,
                            "original_text": article["text"],
                            "title": article["title"],
                            "domain": article["domain"],
                            "url": article["url"],
                            "description": article["description"],
                            "site_name": article["site_name"],
                            "author": article["author"],
                            "published": article["published"],
                            "keywords": keywords,
                            **result,
                        }
                    st.success("URL article summarized and saved to history!")

if "url_summary_result" in st.session_state:
    res = st.session_state.url_summary_result
    orig = res["original_stats"]
    summ = res["summary_stats"]
    comp = res["compression"]

    st.divider()
    st.subheader(f"📊 Summary: {res['title']}")
    st.caption(f"Source Domain: **{res['domain']}** • URL: {res['url']}")

    meta_bits = [
        f"**Site:** {res.get('site_name')}" if res.get("site_name") else "",
        f"**Author:** {res.get('author')}" if res.get("author") else "",
        f"**Published:** {res.get('published')[:10]}" if res.get("published") else "",
        f"**Article words:** {orig['word_count']:,}",
    ]
    meta_line = " • ".join(bit for bit in meta_bits if bit)
    if meta_line:
        st.markdown(meta_line)
    if res.get("description"):
        st.caption(res["description"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Original Words", f"{orig['word_count']:,}")
    m2.metric("Summary Words", f"{summ['word_count']:,}")
    m3.metric("Size Reduction", f"{comp['reduction_percent']}%")
    m4.metric("Compression Ratio", f"{comp['compression_ratio']}x")

    if res.get("keywords"):
        st.markdown("**🏷️ Article Keywords:**")
        kw_html = " ".join(
            [f"<span style='background-color:#e0f2fe; color:#0369a1; padding:4px 10px; border-radius:15px; font-size:0.85rem; margin-right:6px; display:inline-block; margin-bottom:6px;'>{kw} ({count})</span>" for kw, count in res["keywords"]]
        )
        st.markdown(kw_html, unsafe_allow_html=True)

    st.markdown("")
    out_col, orig_col = st.columns(2)

    with out_col:
        with st.container(border=True):
            st.markdown("### ✨ Generated Article Summary")
            st.write(res["summary"])

            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                st.download_button(
                    label="⬇️ TXT",
                    data=res["summary"],
                    file_name="url_summary.txt",
                    mime="text/plain",
                    use_container_width=True,
                    key="url_summary_txt_download",
                )
            with dl_col2:
                pdf_bytes = export_summary_to_pdf(
                    res["summary"],
                    metadata={
                        "source_type": f"URL ({res['domain']})",
                        "method": res["method"],
                        "timestamp": "Just now",
                    },
                )
                st.download_button(
                    label="⬇️ PDF",
                    data=pdf_bytes,
                    file_name="url_summary_report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key="url_summary_pdf_download",
                )

    with orig_col:
        with st.container(border=True):
            st.markdown("### 📄 Extracted Article Text")
            st.write(res["original_text"])
