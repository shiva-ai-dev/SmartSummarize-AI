import unittest

from modules.document_intelligence import (
    ai_grounded_answer,
    build_chunks,
    grounded_answer,
    retrieve_chunks,
)


class DocumentIntelligenceTests(unittest.TestCase):
    def setUp(self):
        self.chunks = build_chunks(
            "study.pdf",
            [
                "The study used a survey methodology. Researchers collected responses from students. "
                "The results showed improved learning outcomes after the intervention."
            ],
            chunk_words=100,
        )

    def test_chunks_keep_page_and_filename(self):
        self.assertEqual(self.chunks[0].filename, "study.pdf")
        self.assertEqual(self.chunks[0].page, 1)

    def test_retrieval_returns_relevant_source(self):
        results = retrieve_chunks(self.chunks, "What methodology was used?", top_k=1)
        self.assertEqual(len(results), 1)
        self.assertGreater(results[0][1], 0)

    def test_answer_has_exact_source(self):
        result = grounded_answer("What methodology was used?", retrieve_chunks(self.chunks, "methodology"))
        self.assertTrue(result["supported"])
        self.assertEqual(result["sources"][0], {"filename": "study.pdf", "page": 1})

    def test_unsupported_question_is_not_invented(self):
        result = grounded_answer("What was the funding source?", retrieve_chunks(self.chunks, "funding source"))
        self.assertFalse(result["supported"])
        self.assertEqual(result["sources"], [])

    def test_broad_summary_question_uses_document_context(self):
        result = ai_grounded_answer("Summarize this document", [], self.chunks)
        self.assertTrue(result["supported"])
        self.assertTrue(result["sources"])


if __name__ == "__main__":
    unittest.main()
