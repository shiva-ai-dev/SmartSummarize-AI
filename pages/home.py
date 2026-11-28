import streamlit as st

st.title("🧠 SmartSummarize AI")
st.subheader("Turn lengthy text, PDFs, and web articles into clear, accurate summaries using AI.")

st.markdown(
    """
    Welcome to **SmartSummarize AI** — an advanced NLP platform built with Python,
    Streamlit, and Hugging Face Transformers. Designed for research, study, and professional productivity.
    """
)

st.divider()

st.markdown("### 🚀 Core Capabilities")

col1, col2, col3 = st.columns(3)

with col1:
    with st.container(border=True):
        st.markdown("#### 📝 Text Summarizer")
        st.write("Paste essays, articles, or notes. Choose between fast Extractive or AI Transformer models.")
        st.caption("Status: ✅ Available Now")

with col2:
    with st.container(border=True):
        st.markdown("#### 📄 PDF Summarizer")
        st.write("Upload research papers or multi-page PDF documents with automatic text chunking.")
        st.caption("Status: ✅ Available Now")

with col3:
    with st.container(border=True):
        st.markdown("#### 🌐 Website URL Summarizer")
        st.write("Paste any article link to clean, extract, and summarize main article content.")
        st.caption("Status: ✅ Available Now")

st.markdown("")
col4, col5, col6 = st.columns(3)

with col4:
    with st.container(border=True):
        st.markdown("#### 🏷️ Keyword Extraction")
        st.write("Identify core concepts, key phrases, and frequency distributions automatically.")
        st.caption("Status: ✅ Available Now")

with col5:
    with st.container(border=True):
        st.markdown("#### 📊 SQLite History & Stats")
        st.write("Save and search past summaries. View usage analytics and interactive Plotly charts.")
        st.caption("Status: ✅ Available Now")

with col6:
    with st.container(border=True):
        st.markdown("#### 📥 Clean Exports")
        st.write("Download formatted summaries as .TXT or .PDF reports with one click.")
        st.caption("Status: ✅ Available Now")

st.divider()

st.info(
    "👈 Use the **sidebar navigation** on the left to jump directly into any summarizer, "
    "explore your history, or view analytics on the dashboard!"
)
