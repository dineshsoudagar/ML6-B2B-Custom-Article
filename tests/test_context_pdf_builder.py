from __future__ import annotations

import importlib.util
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from app.schemas.web_context import CompanyWebContext, ScrapedPage


class ContextPdfBuilderTests(unittest.TestCase):
    @unittest.skipIf(importlib.util.find_spec("reportlab") is None, "reportlab is not installed")
    @unittest.skipIf(importlib.util.find_spec("fitz") is None, "PyMuPDF is not installed")
    def test_pdf_creation_is_parseable_by_pymupdf(self) -> None:
        from app.services.context_pdf_builder import build_context_pdf
        import fitz

        context = CompanyWebContext(
            company_id="nexaai",
            role="sender",
            root_url="https://example.com",
            crawled_at=datetime(2026, 6, 20, 9, 0, tzinfo=UTC),
            pages=(
                ScrapedPage(
                    url="https://example.com/about",
                    title="About Example",
                    headings=("Example AI Revenue Platform",),
                    paragraphs=(
                        "Example AI helps marketing teams generate relevant campaigns from reliable customer context.",
                    ),
                    bullets=("Automated research summaries for sales and marketing teams.",),
                ),
            ),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "context.pdf"
            build_context_pdf(context, output_path)

            self.assertTrue(output_path.exists())
            with fitz.open(output_path) as document:
                parsed_text = "\n".join(page.get_text("text") for page in document)

        self.assertIn("https://example.com/about", parsed_text)
        self.assertIn("Company Website Dump", parsed_text)
        self.assertIn("Crawled Page Inventory", parsed_text)
        self.assertIn("Full Page Dump", parsed_text)
        self.assertIn("Example AI Revenue Platform", parsed_text)
        self.assertIn("marketing teams generate relevant campaigns", parsed_text)


if __name__ == "__main__":
    unittest.main()
