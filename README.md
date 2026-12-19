# 🧠 SmartSummarize AI

SmartSummarize AI is a production-grade, AI-powered Text Summarization and Knowledge Extraction platform built with Python, Streamlit, Hugging Face Transformers, and SQLite.

Designed for students, researchers, and professionals to condense lengthy texts, PDF documents, and web articles into concise summaries within seconds.

---

## 🚀 Key Features

- **Text Summarization:** Paste lengthy text and choose between fast Extractive NLP or Deep Learning AI Transformer models (BART / T5).
- **PDF Document Processing:** Upload multi-page PDF research papers with automatic chunk-based summarization.
- **Website URL Scraping:** Extract and summarize main article content from any news link or blog.
- **Keyword & Phrase Extraction:** Identify core concepts and term frequencies automatically.
- **Advanced Analytics Dashboard:** Track usage statistics and data visualizations with Plotly.
- **SQLite Summary History:** Save, search, view, and delete previous summaries.
- **Clean Export Options:** Download summaries instantly as `.TXT` or formatted `.PDF` reports.

---

## 🛠️ Technology Stack

- **Programming Language:** Python 3.11
- **Frontend / UI:** Streamlit + Custom CSS
- **AI / NLP:** Hugging Face Transformers (`distilbart-cnn-12-6`), NLTK, spaCy
- **PDF Processing:** PyMuPDF (`fitz`)
- **Web Scraping:** BeautifulSoup4, Requests
- **Database & Analytics:** SQLite, Pandas, Plotly
- **Export Manager:** FPDF2

---

## 📂 Project Architecture

```text
SmartSummarize-AI/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── modules/
│   ├── summarizer.py
│   ├── pdf_reader.py
│   ├── url_reader.py
│   ├── keyword_extractor.py
│   ├── text_processor.py  
│   ├── export_manager.py
│   ├── document_intelligence.py
│   ├── learning_assistant.py
│   └── advanced_document_analysis.py
├── database/
│   └── db.py
├── models/
│   └── model_loader.py
├── pages/
│   ├── home.py
│   ├── text_summary.py
│   ├── pdf_summary.py
│   ├── url_summary.py
│   ├── document_intelligence.py
│   ├── learning_assistant.py
│   ├── advanced_analysis.py
│   ├── library.py
│   ├── history.py
│   ├── dashboard.py
│   └── about.py
├── tests/
│   ├── test_core.py
│   └── test_document_intelligence.py
└── assets/
    └── style.css
```

---

## 🚀 Installation & Running Locally

1. Clone or download the repository.
2. Open terminal inside `SmartSummarize-AI/`.
3. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/Scripts/activate  # On Windows PowerShell: .\.venv\Scripts\Activate.ps1
   ```
4. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
5. Run the Streamlit application:
   ```bash
   streamlit run app.py
   ```

---

## 📝 Resume Project Description

**SmartSummarize AI — AI-Powered Text Summarization Platform** *(Python, Streamlit, Hugging Face, PyMuPDF, SQLite, Plotly)*
- Designed and developed a modular NLP web application that converts lengthy documents, PDFs, and website articles into concise, context-aware summaries.
- Integrated Hugging Face Transformer models (BART/T5) with intelligent chunking strategies to handle long documents exceeding token limits.
- Implemented SQLite database persistence, keyword extraction, and Plotly analytics dashboards.
- Enabled one-click export functionality for generating clean `.TXT` and `.PDF` summary reports.

---

## 💡 Technical Interview Q&A

**Q: How do you handle long documents that exceed Hugging Face model token limits (e.g. 1024 tokens)?**  
*A:* We implemented chunk-based text processing (`chunk_text_by_words`). The application splits large documents into manageable segments (~700 words each), summarizes each chunk independently using the Transformer pipeline, and combines the results.

**Q: Why support both Extractive and Abstractive summarization?**  
*A:* Extractive summarization uses NLTK sentence frequency scoring—it runs instantly on any CPU and never hallucinates facts. Abstractive summarization uses Transformer models (BART/T5) to paraphrase and generate natural summaries. Providing both ensures speed, reliability, and flexibility.

**Q: How is the application state managed across Streamlit reruns?**  
*A:* We use Streamlit's built-in `st.session_state` dictionary to persist generated summaries, selected parameters, and session variables across UI reruns.
