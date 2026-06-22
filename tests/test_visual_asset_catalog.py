from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app.services.visual_asset_catalog import write_parsed_image_catalog, write_top_asset_catalog


class VisualAssetCatalogTests(unittest.TestCase):
    def test_parsed_images_serialize_with_caption_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            output_path = Path(tmp_dir_name) / "images.json"

            write_parsed_image_catalog(
                [
                    {
                        "image_id": "img_1",
                        "company_id": "sap",
                        "path": "parsed/sender/images/img_1.png",
                        "caption": "",
                        "vlm_caption": "VLM caption",
                        "description": "Fallback description",
                        "source": {"source_pdf": "sap.pdf", "page_number": 2, "bbox": [1, 2, 3, 4]},
                        "metadata": {"width": 640, "height": 480, "classification_source": "vlm"},
                    }
                ],
                output_path,
                role="sender",
            )

            payload = json.loads(output_path.read_text(encoding="utf-8"))

            self.assertEqual(payload["schema_name"], "parsed_image_catalog_v1")
            self.assertEqual(payload["image_count"], 1)
            self.assertEqual(payload["images"][0]["caption"], "VLM caption")
            self.assertEqual(payload["images"][0]["page_number"], 2)
            self.assertEqual(payload["images"][0]["width"], 640)
            self.assertEqual(payload["images"][0]["classification_source"], "vlm")

    def test_raw_image_catalog_uses_single_aggregated_description(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            output_path = Path(tmp_dir_name) / "images.json"

            write_parsed_image_catalog(
                [
                    {
                        "image_id": "img_1",
                        "company_id": "dhl",
                        "path": "parsed/receiver/images/img_1.png",
                        "caption": "",
                        "description": (
                            "Raw image extracted from the PDF. No VLM classification applied. Source page 19. "
                            "Image size 768x388 px. Nearby text: Global air freight capacity is organized across "
                            "owned and purchased capacity. Docling label: picture."
                        ),
                        "asset_type": "raw_extracted_image",
                        "source": {"source_pdf": "dhl.pdf", "page_number": 19},
                        "width": 768,
                        "height": 388,
                        "classification_source": "raw_extraction",
                    }
                ],
                output_path,
                role="receiver",
            )

            image = json.loads(output_path.read_text(encoding="utf-8"))["images"][0]

            self.assertEqual(image["caption"], "Global air freight capacity is organized across owned and purchased capacity.")
            self.assertIn("Nearby document context", image["description"])
            self.assertEqual(image["description_source"], "source_context")
            self.assertIn("Global air freight capacity", image["description"])
            self.assertNotIn("technical_description", image)
            self.assertNotIn("source_context", image)
            self.assertNotIn("vlm_caption", image)

    def test_image_catalog_description_includes_ocr_and_vlm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            output_path = Path(tmp_dir_name) / "images.json"

            write_parsed_image_catalog(
                [
                    {
                        "image_id": "img_1",
                        "company_id": "sap",
                        "path": "parsed/sender/images/img_1.png",
                        "caption": "",
                        "vlm_caption": "a blue SAP brand logo",
                        "description": "",
                        "asset_type": "logo",
                        "source": {"source_pdf": "sap.pdf", "page_number": 1},
                        "metadata": {"ocr_text": "SAP", "classification_source": "vlm"},
                    }
                ],
                output_path,
                role="sender",
            )

            image = json.loads(output_path.read_text(encoding="utf-8"))["images"][0]

            self.assertEqual(image["caption"], "a blue SAP brand logo")
            self.assertIn("Visual: a blue SAP brand logo.", image["description"])
            self.assertIn("Visible text: SAP.", image["description"])
            self.assertEqual(image["description_source"], "vlm+ocr")

    def test_catalog_caption_stays_short_when_description_is_aggregated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            output_path = Path(tmp_dir_name) / "images.json"

            write_parsed_image_catalog(
                [
                    {
                        "image_id": "img_1",
                        "company_id": "sap",
                        "path": "parsed/sender/images/img_1.png",
                        "caption": "",
                        "description": "Visual: a blue SAP logo. Visible text: SAP. Nearby document context: SAP Business AI.",
                        "asset_type": "logo",
                        "source": {"source_pdf": "sap.pdf", "page_number": 1},
                    }
                ],
                output_path,
                role="sender",
            )

            image = json.loads(output_path.read_text(encoding="utf-8"))["images"][0]

            self.assertEqual(image["caption"], "a blue SAP logo")
            self.assertIn("Visible text", image["description"])

    def test_top_assets_pin_sender_and_receiver_logos_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            output_path = Path(tmp_dir_name) / "top_assets.json"
            sender_profile = {
                "company_id": "sap",
                "visual_assets": [
                    {
                        "asset_id": "sender_low",
                        "role": "sender",
                        "asset_type": "logo",
                        "path": "sap-low.png",
                        "caption": "SAP logo",
                        "score": 0.1,
                    },
                    {
                        "asset_id": "sender_high",
                        "role": "sender",
                        "asset_type": "chart_or_diagram",
                        "path": "sap-high.png",
                        "description": "Sender high description",
                        "score": 0.9,
                    },
                ]
            }
            receiver_profile = {
                "company_id": "dhl",
                "visual_assets": [
                    {
                        "asset_id": "receiver_mid",
                        "role": "receiver",
                        "asset_type": "logo",
                        "path": "dhl-mid.png",
                        "caption": "DHL logo",
                        "score": 0.5,
                    }
                ]
            }

            write_top_asset_catalog(
                sender_profile=sender_profile,
                receiver_profile=receiver_profile,
                output_path=output_path,
                limit=2,
            )

            payload = json.loads(output_path.read_text(encoding="utf-8"))

            self.assertEqual(payload["schema_name"], "top_visual_assets_v1")
            self.assertEqual(payload["asset_count"], 2)
            self.assertEqual([asset["asset_id"] for asset in payload["assets"]], ["sender_low", "receiver_mid"])
            self.assertEqual([asset["catalog_role"] for asset in payload["assets"]], ["sender_logo", "receiver_logo"])
            self.assertEqual(payload["assets"][0]["logo_owner"], "sap")
            self.assertGreaterEqual(payload["assets"][0]["logo_confidence"], 0.8)

    def test_top_assets_reject_unverified_customer_logo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            output_path = Path(tmp_dir_name) / "top_assets.json"
            sender_profile = {
                "company_id": "sap",
                "visual_assets": [
                    {
                        "asset_id": "sender_customer_logo",
                        "role": "sender",
                        "asset_type": "logo",
                        "path": "sbb-logo.png",
                        "caption": "SBB CFF FFS logo",
                        "score": 1.0,
                    },
                    {
                        "asset_id": "sender_chart",
                        "role": "sender",
                        "asset_type": "chart_or_diagram",
                        "path": "sap-chart.png",
                        "caption": "SAP automation chart",
                        "score": 0.8,
                    },
                ],
            }
            receiver_profile = {
                "company_id": "dhl",
                "visual_assets": [
                    {
                        "asset_id": "receiver_logo",
                        "role": "receiver",
                        "asset_type": "logo",
                        "path": "dhl-logo.png",
                        "caption": "DHL logo",
                        "score": 1.0,
                    }
                ],
            }

            write_top_asset_catalog(
                sender_profile=sender_profile,
                receiver_profile=receiver_profile,
                output_path=output_path,
                limit=3,
            )

            payload = json.loads(output_path.read_text(encoding="utf-8"))
            asset_ids = [asset["asset_id"] for asset in payload["assets"]]

            self.assertNotIn("sender_customer_logo", asset_ids)
            self.assertNotIn("sender_logo", [asset.get("catalog_role") for asset in payload["assets"]])
            self.assertIn("receiver_logo", asset_ids)
            self.assertTrue(any("Rejected sender logo candidate sender_customer_logo" in warning for warning in payload["warnings"]))

    def test_top_assets_use_llm_ranker_for_supporting_images_after_logos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            output_path = Path(tmp_dir_name) / "top_assets.json"
            sender_profile = {
                "company_id": "sap",
                "visual_assets": [
                    {"asset_id": "sender_logo", "role": "sender", "asset_type": "logo", "caption": "SAP logo", "path": "sap-logo.png"},
                    {"asset_id": "sender_chart", "role": "sender", "asset_type": "chart_or_diagram", "caption": "SAP automation chart", "path": "sap-chart.png"},
                ]
            }
            receiver_profile = {
                "company_id": "dhl",
                "visual_assets": [
                    {"asset_id": "receiver_logo", "role": "receiver", "asset_type": "logo", "caption": "DHL logo", "path": "dhl-logo.png"},
                    {"asset_id": "receiver_network", "role": "receiver", "asset_type": "chart_or_diagram", "caption": "DHL network capacity", "path": "dhl-network.png"},
                ]
            }

            def fake_ranker(**_kwargs):
                return (
                    [
                        {"ref": "receiver:receiver_network", "usage": "supporting_chart", "reason": "Best receiver operations context."},
                        {"ref": "sender:sender_chart", "usage": "supporting_chart", "reason": "Best sender capability context."},
                    ],
                    (),
                )

            write_top_asset_catalog(
                sender_profile=sender_profile,
                receiver_profile=receiver_profile,
                output_path=output_path,
                limit=4,
                provider="unsloth",
                llm_ranker=fake_ranker,
            )

            payload = json.loads(output_path.read_text(encoding="utf-8"))

            self.assertEqual(
                [asset["asset_id"] for asset in payload["assets"]],
                ["sender_logo", "receiver_logo", "receiver_network", "sender_chart"],
            )
            self.assertEqual(payload["assets"][2]["selection_source"], "llm_asset_ranking")
            self.assertEqual(payload["assets"][2]["suggested_usage"], "supporting_chart")


if __name__ == "__main__":
    unittest.main()
