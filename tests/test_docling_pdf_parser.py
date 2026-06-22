from __future__ import annotations

import json
import tempfile
import unittest
from base64 import b64encode
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

from PIL import Image

from app.schemas.pdf_context import ParsedPdfDocument
from app.services.docling_pdf_parser import (
    build_image_records,
    chunks_from_docling_dict,
    chunks_from_markdown,
    parse_page_selection,
    source_reference_from_item,
    write_parsed_document,
)


class FakeImageRef:
    def __init__(self, uri: str) -> None:
        self.uri = uri


class FakePicture:
    def __init__(self, uri: str) -> None:
        self.image = FakeImageRef(uri)


class FakeDocument:
    def __init__(self, pictures: list[FakePicture]) -> None:
        self.pictures = pictures


class DoclingPdfParserTests(unittest.TestCase):
    def test_chunks_from_docling_dict_keep_text_page_and_bbox(self) -> None:
        raw_document = {
            "texts": [
                {
                    "text": "AI Automation Platform",
                    "label": "section_header",
                    "prov": [{"page_no": 2, "bbox": {"l": 10, "t": 20, "r": 300, "b": 50}}],
                    "self_ref": "#/texts/0",
                },
                {
                    "text": "NexaAI offers workflow automation services for enterprise operations.",
                    "label": "text",
                    "prov": [{"page_no": 2, "bbox": {"l": 10, "t": 60, "r": 420, "b": 100}}],
                    "self_ref": "#/texts/1",
                },
            ]
        }

        chunks = chunks_from_docling_dict(
            raw_document=raw_document,
            source_pdf="sender.pdf",
            company_id="nexaai",
            role="sender",
        )

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].kind, "heading")
        self.assertEqual(chunks[1].source.page_number, 2)
        self.assertEqual(chunks[1].source.bbox, (10.0, 60.0, 420.0, 100.0))
        self.assertEqual(chunks[1].section_path, ("AI Automation Platform",))

    def test_source_reference_maps_batched_page_numbers_to_original_pdf_pages(self) -> None:
        item = {"prov": [{"page_no": 2, "bbox": {"l": 1, "t": 2, "r": 3, "b": 4}}]}

        source = source_reference_from_item(
            item,
            source_pdf="annual-report.pdf",
            page_number_map={1: 51, 2: 52, 3: 53},
        )

        self.assertEqual(source.source_pdf, "annual-report.pdf")
        self.assertEqual(source.page_number, 52)
        self.assertEqual(source.bbox, (1.0, 2.0, 3.0, 4.0))

    def test_parse_page_selection_accepts_ranges_and_removes_duplicates(self) -> None:
        self.assertEqual(parse_page_selection("1-3, 3, 8", total_pages=10), [1, 2, 3, 8])

    def test_parse_page_selection_rejects_pages_outside_pdf(self) -> None:
        with self.assertRaises(ValueError):
            parse_page_selection("1,11", total_pages=10)

    def test_parse_page_selection_rejects_descending_ranges(self) -> None:
        with self.assertRaises(ValueError):
            parse_page_selection("5-3", total_pages=10)

    def test_chunks_from_markdown_are_fallback_when_docling_dict_is_sparse(self) -> None:
        chunks = chunks_from_markdown(
            markdown="# Services\n\nNexaAI provides AI agents for customer support.\n\n- CRM automation",
            source_pdf="sender.pdf",
            company_id="nexaai",
            role="sender",
        )

        self.assertEqual([chunk.kind for chunk in chunks], ["heading", "text", "list"])
        self.assertEqual(chunks[1].section_path, ("Services",))

    def test_write_parsed_document_outputs_json_and_markdown(self) -> None:
        chunks = chunks_from_markdown(
            markdown="# Services\n\nNexaAI provides AI agents.",
            source_pdf="sender.pdf",
            company_id="nexaai",
            role="sender",
        )
        document = ParsedPdfDocument(
            company_id="nexaai",
            role="sender",
            source_pdf="sender.pdf",
            parsed_at=datetime(2026, 6, 20, 10, 0, tzinfo=UTC),
            markdown="# Services\n\nNexaAI provides AI agents.",
            chunks=tuple(chunks),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            json_path, markdown_path = write_parsed_document(document, Path(temp_dir))
            parsed_json = json.loads(json_path.read_text(encoding="utf-8"))

        self.assertTrue(json_path.name.endswith("_parsed.json"))
        self.assertTrue(markdown_path.name.endswith("_parsed.md"))
        self.assertEqual(parsed_json["company_id"], "nexaai")
        self.assertEqual(parsed_json["chunks"][0]["source"]["source_pdf"], "sender.pdf")

    def test_build_image_records_saves_picture_files_and_descriptions(self) -> None:
        image = Image.new("RGB", (120, 60), color="white")
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        uri = f"data:image/png;base64,{b64encode(buffer.getvalue()).decode('ascii')}"
        raw_document = {
            "pictures": [
                {
                    "label": "picture",
                    "caption_text": "NexaAI logo",
                    "prov": [{"page_no": 1, "bbox": {"l": 10, "t": 780, "r": 130, "b": 720}}],
                    "self_ref": "#/pictures/0",
                }
            ]
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            images = build_image_records(
                document=FakeDocument([FakePicture(uri)]),
                raw_document=raw_document,
                source_pdf="sender.pdf",
                company_id="nexaai",
                role="sender",
                image_output_dir=Path(temp_dir),
            )

            self.assertEqual(len(images), 1)
            self.assertIsNotNone(images[0].path)
            self.assertTrue(images[0].path.exists())
            self.assertEqual(images[0].width, 120)
            self.assertEqual(images[0].height, 60)
            self.assertEqual(images[0].asset_type, "raw_extracted_image")
            self.assertEqual(images[0].classification_source, "raw_extraction")
            self.assertIn("NexaAI logo", images[0].description)


if __name__ == "__main__":
    unittest.main()
