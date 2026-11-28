import streamlit as st

st.title("ℹ️ About SmartSummarize AI")
st.write(
    "SmartSummarize AI is a portfolio-ready, production-grade AI summarization platform "
    "built for B.Tech CSIT students, researchers, and professionals."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🛠️ Complete Technology Stack")
    st.markdown(
        """
        - **Frontend:** Streamlit + Custom CSS
        - **AI / NLP:** Hugging Face Transformers (BART, T5), NLTK, spaCy
        - **PDF Processing:** PyMuPDF (`fitz`)
        - **Web Scraping:** BeautifulSoup4 & Requests
        - **Database & Analytics:** SQLite, Pandas, Plotly
        - **Export:** FPDF2 (PDF generation)
        """
    )

with col2:
    st.markdown("### 🎯 Key Engineering Highlights")
    st.markdown(
        """
        - **Modular Architecture:** Clean separation of UI pages, modules, database, and models.
        - **Chunk-Based Processing:** Handles long documents exceeding model token limits.
        - **Dual Engine:** Offers both fast extractive NLP and deep learning transformer models.
        - **100% Open Source:** Built entirely on open-source libraries without paid APIs.
        """
    )

st.divider()

st.warning(
    "**Responsible AI Notice:** Automated summaries condense information and may "
    "occasionally omit supporting context. Always verify critical facts against the original source."
)
