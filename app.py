from pathlib import Path

import streamlit as st

from database.db import init_db

st.set_page_config(
    page_title="SmartSummarize AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

init_db()

home_page = st.Page("pages/home.py", title="Home", icon="🏠", default=True)
text_summary_page = st.Page("pages/text_summary.py", title="Text Summarizer", icon="📝")
pdf_summary_page = st.Page("pages/pdf_summary.py", title="PDF Summarizer", icon="📄")
url_summary_page = st.Page("pages/url_summary.py", title="URL Summarizer", icon="🌐")
document_intelligence_page = st.Page("pages/document_intelligence.py", title="Document Intelligence", icon="🧠")
pdf_ask_ai_page = st.Page("pages/pdf_ask_ai.py", title="Ask AI (PDF)", icon="💬")
learning_assistant_page = st.Page("pages/learning_assistant.py", title="Learning Assistant", icon="🎓")
advanced_analysis_page = st.Page("pages/advanced_analysis.py", title="Advanced Analysis", icon="🔬")
library_page = st.Page("pages/library.py", title="Document Library", icon="🗂️")
history_page = st.Page("pages/history.py", title="History & Archive", icon="📚")
dashboard_page = st.Page("pages/dashboard.py", title="Analytics Dashboard", icon="📊")
about_page = st.Page("pages/about.py", title="About", icon="ℹ️")

pg = st.navigation(
    {
        "Workspace": [home_page, text_summary_page, pdf_summary_page, url_summary_page, document_intelligence_page, pdf_ask_ai_page, learning_assistant_page, advanced_analysis_page, library_page],
        "Insights": [dashboard_page, history_page],
        "Help": [about_page],
    }
)

with st.sidebar:
    st.markdown("## 🧠 SmartSummarize")
    st.caption("AI document intelligence workspace")
    st.divider()
    st.info("Tip: Start with Text Summarizer, then explore PDF and URL workflows.")
    st.divider()
    st.caption("v1.1 • Built with Python & Streamlit")

pg.run()
