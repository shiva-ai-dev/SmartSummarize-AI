import io
import unittest
from pathlib import Path
from unittest.mock import patch

from modules.export_manager import export_summary_to_pdf
from modules.pdf_reader import extract_text_from_pdf
from modules.summarizer import extractive_summarize
from modules.text_processor import validate_text_input
from modules.url_reader import _validate_public_url


class CoreFunctionalityTests(unittest.TestCase):
    def test_empty_text_is_rejected(self):
        valid, message = validate_text_input("")
        self.assertFalse(valid)
        self.assertIn("enter", message.lower())

    def test_short_text_is_rejected(self):
        valid, message = validate_text_input("one two three")
        self.assertFalse(valid)
        self.assertIn("at least", message.lower())

    def test_extractive_summary_returns_metrics(self):
        text = " ".join([
            "Artificial intelligence helps people analyze information quickly.",
            "Summarization reduces long documents into useful explanations.",
            "Students use these systems for revision and research.",
            "Reliable systems should preserve important facts and context.",
            "Clear interfaces make document tools easier to use.",
        ])
        result = extractive_summarize(text, "Short")
        self.assertTrue(result["summary"])
        self.assertIn("compression", result)

    def test_pdf_export_returns_bytes(self):
        result = export_summary_to_pdf("A short summary for testing.")
        self.assertIsInstance(result, bytes)
        self.assertTrue(result.startswith(b"%PDF"))

    def test_invalid_url_is_rejected(self):
        with self.assertRaises(ValueError):
            _validate_public_url("file:///etc/passwd")

    @patch("modules.url_reader.socket.getaddrinfo", return_value=[(None, None, None, None, ("127.0.0.1", 0))])
    def test_private_url_is_rejected(self, _mock_dns):
        with self.assertRaises(ValueError):
            _validate_public_url("http://localhost:8501")

    def test_invalid_pdf_is_rejected(self):
        with self.assertRaises(ValueError):
            extract_text_from_pdf(io.BytesIO(b"not a pdf"))


if __name__ == "__main__":
    unittest.main()
