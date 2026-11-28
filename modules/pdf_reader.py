from modules.text_processor import clean_text

MAX_PDF_BYTES = 50 * 1024 * 1024


def extract_text_from_pdf(uploaded_file) -> tuple[str, dict, list[str]]:
    """
    Extract text page by page from an uploaded PDF file using PyMuPDF.
    Returns (full_text, metadata, page_texts).
    """
    try:
        import fitz  # PyMuPDF
        # Use a stable byte snapshot so widget reruns never consume the upload cursor.
        pdf_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
        if len(pdf_bytes) > MAX_PDF_BYTES:
            raise ValueError(f"PDF is too large. Maximum supported size is {MAX_PDF_BYTES // (1024 * 1024)} MB.")
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")

        metadata = {
            "page_count": len(doc),
            "title": doc.metadata.get("title", "") if doc.metadata else "",
            "author": doc.metadata.get("author", "") if doc.metadata else "",
            "is_scanned": False,
        }

        page_texts = []
        full_text_parts = []
        total_chars = 0

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            text = page.get_text()
            page_texts.append(text)
            full_text_parts.append(text)
            total_chars += len(text.strip())

        full_text = clean_text("\n\n".join(full_text_parts))

        # Check if the PDF is likely a scanned image PDF (very low text density)
        if metadata["page_count"] > 0 and (total_chars / metadata["page_count"]) < 50:
            metadata["is_scanned"] = True

        doc.close()
        return full_text, metadata, page_texts

    except Exception as e:
        raise ValueError(f"Could not read PDF file. Error: {str(e)}")
