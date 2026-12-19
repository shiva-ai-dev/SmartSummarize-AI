from __future__ import annotations

import io
import json
from typing import Any


def export_content(content: Any, format_name: str = "txt", metadata: dict | None = None) -> bytes:
    """Export text or structured content to a portable byte stream.

    Supported formats are txt, json, and csv. DOCX/PDF have dedicated helpers.
    """
    fmt = format_name.lower().lstrip(".")
    if fmt == "txt":
        text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, indent=2)
        return text.encode("utf-8")
    if fmt == "json":
        payload = {"metadata": metadata or {}, "content": content}
        return json.dumps(payload, ensure_ascii=False, indent=2, default=str).encode("utf-8")
    if fmt == "csv":
        import csv
        import io as _io
        rows = content if isinstance(content, list) else [content]
        if not rows or not all(isinstance(row, dict) for row in rows):
            raise ValueError("CSV export requires a list of dictionaries.")
        stream = _io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader(); writer.writerows(rows)
        return stream.getvalue().encode("utf-8")
    raise ValueError(f"Unsupported export format: {format_name}")


def export_content_to_docx(content: str, metadata: dict | None = None) -> bytes:
    """Generate a DOCX document; python-docx remains an optional dependency."""
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("DOCX export requires the optional python-docx package.") from exc
    document = Document()
    document.add_heading((metadata or {}).get("title", "SmartSummarize AI Export"), level=1)
    if metadata:
        for key in ("source_type", "method", "timestamp"):
            if metadata.get(key):
                document.add_paragraph(f"{key.replace('_', ' ').title()}: {metadata[key]}")
    for paragraph in str(content).splitlines() or [""]:
        document.add_paragraph(paragraph)
    output = io.BytesIO()
    document.save(output)
    return output.getvalue()


def export_summary_to_docx(summary_text: str, metadata: dict | None = None) -> bytes:
    return export_content_to_docx(summary_text, metadata)


def _find_unicode_font(text: str = "") -> dict[str, str] | None:
    """Locate a system TrueType font that supports the scripts used in the text."""
    from pathlib import Path

    def family(regular: str, bold: str, italic: str, bold_italic: str) -> dict[str, str]:
        return {
            "": regular,
            "B": bold if Path(bold).exists() else regular,
            "I": italic if Path(italic).exists() else regular,
            "BI": bold_italic if Path(bold_italic).exists() else regular,
        }

    candidates: list[dict[str, str]] = []

    if any("\u0900" <= char <= "\u097f" for char in text):
        candidates.append(
            family(
                "C:/Windows/Fonts/Nirmala.ttf",
                "C:/Windows/Fonts/Nirmala.ttf",
                "C:/Windows/Fonts/Nirmala.ttf",
                "C:/Windows/Fonts/Nirmala.ttf",
            )
        )
    if any(
        "\u4e00" <= char <= "\u9fff" or "\u3040" <= char <= "\u30ff" or "\uac00" <= char <= "\ud7af"
        for char in text
    ):
        candidates.extend([
            family("C:/Windows/Fonts/msyh.ttf", "C:/Windows/Fonts/msyh.ttf", "C:/Windows/Fonts/msyh.ttf", "C:/Windows/Fonts/msyh.ttf"),
            family("C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/simsun.ttc"),
            family("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        ])

    candidates.extend([
        family(
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/segoeuii.ttf",
            "C:/Windows/Fonts/segoeuiz.ttf",
        ),
        family(
            "C:/Windows/Fonts/arialuni.ttf",
            "C:/Windows/Fonts/arialuni.ttf",
            "C:/Windows/Fonts/arialuni.ttf",
            "C:/Windows/Fonts/arialuni.ttf",
        ),
        family(
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/ariali.ttf",
            "C:/Windows/Fonts/arialbi.ttf",
        ),
        family(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
        ),
        family(
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans-Oblique.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans-BoldOblique.ttf",
        ),
        family(
            "/Library/Fonts/Arial Unicode.ttf",
            "/Library/Fonts/Arial Unicode.ttf",
            "/Library/Fonts/Arial Unicode.ttf",
            "/Library/Fonts/Arial Unicode.ttf",
        ),
    ])
    for mapping in candidates:
        if Path(mapping[""]).exists():
            return mapping
    return None


def _get_pdf_class(font_family: str = "helvetica"):
    try:
        from fpdf import FPDF
    except ImportError as exc:
        raise RuntimeError("PDF export requires the fpdf2 package.") from exc

    class SummaryPDF(FPDF):
        def header(self):
            self.set_font(font_family, "B", 14)
            self.set_text_color(40, 40, 40)
            self.cell(0, 10, "SmartSummarize AI - Summary Report", align="C", new_x="LMARGIN", new_y="NEXT")
            self.set_font(font_family, "I", 9)
            self.set_text_color(120, 120, 120)
            self.cell(0, 6, "Generated by SmartSummarize AI Platform", align="C", new_x="LMARGIN", new_y="NEXT")
            self.ln(5)

        def footer(self):
            self.set_y(-15)
            self.set_font(font_family, "I", 8)
            self.set_text_color(150, 150, 150)
            self.cell(0, 10, f"Page {self.page_no()}", align="C")

    return SummaryPDF


def export_summary_to_pdf(summary_text: str, metadata: dict | None = None) -> bytes:
    """Generate a clean PDF byte stream, converting fpdf2 bytearray output to bytes."""
    font_files = _find_unicode_font(summary_text)
    family = "summaryfont" if font_files else "helvetica"

    def safe(value: object) -> str:
        text = str(value)
        if font_files:
            return text
        return text.encode("latin-1", "replace").decode("latin-1")

    pdf = _get_pdf_class(family)()
    if font_files:
        try:
            for style, path in font_files.items():
                pdf.add_font(family=family, style=style, fname=path)
        except Exception:
            # If the system font cannot be embedded, fall back to core fonts.
            font_files = None
            family = "helvetica"
            pdf = _get_pdf_class(family)()

    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    if metadata:
        pdf.set_font(family, "B", 10)
        pdf.set_text_color(100, 100, 100)
        pdf.cell(0, 6, safe(f"Source Type: {metadata.get('source_type', 'Text')}"), new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 6, safe(f"Method: {metadata.get('method', 'AI Summary')}"), new_x="LMARGIN", new_y="NEXT")
        pdf.cell(0, 6, safe(f"Timestamp: {metadata.get('timestamp', '')}"), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(5)

    pdf.set_font(family, "B", 12)
    pdf.set_text_color(30, 30, 30)
    pdf.cell(0, 8, "Executive Summary:", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font(family, "", 10)
    pdf.set_text_color(50, 50, 50)
    pdf.multi_cell(0, 6, safe(summary_text))
    return bytes(pdf.output())
