from __future__ import annotations

import unittest

from app.services.company_context_curator import clean_asset_text, curate_company_context


class CompanyContextCuratorTests(unittest.TestCase):
    def test_sender_profile_selects_offerings_and_technology_evidence(self) -> None:
        parsed = {
            "company_id": "sap",
            "role": "sender",
            "source_pdf": "sap.pdf",
            "chunks": [
                {
                    "chunk_id": "c1",
                    "kind": "text",
                    "text": "SAP Business AI provides cloud solutions and AI services for enterprise workflows.",
                    "source": {"source_pdf": "sap.pdf", "page_number": 4},
                    "section_path": ["SAP Business AI"],
                },
                {
                    "chunk_id": "c2",
                    "kind": "text",
                    "text": "PUBLIC",
                    "source": {"source_pdf": "sap.pdf", "page_number": 4},
                },
            ],
            "images": [],
        }

        profile = curate_company_context(parsed, max_evidence_per_section=5)

        self.assertEqual(profile.company_id, "sap")
        self.assertEqual(profile.role, "sender")
        self.assertTrue(any(section.category == "offerings" and section.evidence_ids for section in profile.sections))
        self.assertTrue(any(section.category == "technologies" and section.evidence_ids for section in profile.sections))
        self.assertEqual(len(profile.evidence), 1)
        self.assertEqual(profile.curator_name, "deterministic_company_context_curator_v2")
        self.assertEqual(profile.curation_metadata["version"], "v2")
        self.assertIn("capability", profile.evidence[0].signal_tags)
        self.assertTrue(profile.evidence[0].summary)

    def test_receiver_profile_selects_challenges_and_operations(self) -> None:
        parsed = {
            "company_id": "dhl",
            "role": "receiver",
            "source_pdf": "dhl.pdf",
            "chunks": [
                {
                    "chunk_id": "c1",
                    "kind": "text",
                    "text": "DHL operates a global logistics network with transport, warehouse, and delivery operations.",
                    "source": {"source_pdf": "dhl.pdf", "page_number": 5},
                    "section_path": ["Operations"],
                },
                {
                    "chunk_id": "c2",
                    "kind": "text",
                    "text": "Supply chain diversification increases operational risk, cost pressure, and logistics complexity.",
                    "source": {"source_pdf": "dhl.pdf", "page_number": 6},
                    "section_path": ["Risk"],
                },
            ],
            "images": [],
        }

        profile = curate_company_context(parsed, max_evidence_per_section=5)

        self.assertTrue(any(section.category == "operations" and section.evidence_ids for section in profile.sections))
        self.assertTrue(any(section.category == "challenges" and section.evidence_ids for section in profile.sections))
        self.assertEqual(len(profile.evidence), 2)

    def test_structured_evidence_extracts_metrics_entities_and_signal_tags(self) -> None:
        parsed = {
            "company_id": "dhl",
            "role": "receiver",
            "source_pdf": "dhl.pdf",
            "chunks": [
                {
                    "chunk_id": "c1",
                    "kind": "text",
                    "text": (
                        "DHL Group generated revenue of EUR 81.8 billion in 2024 while investing in digital "
                        "automation across its logistics network."
                    ),
                    "source": {"source_pdf": "dhl.pdf", "page_number": 12},
                    "section_path": ["Financials"],
                }
            ],
            "images": [],
        }

        profile = curate_company_context(parsed, max_evidence_per_section=5)
        evidence = profile.evidence[0]

        self.assertIn(evidence.evidence_type, {"capability", "technology", "financial"})
        self.assertIn("81.8 billion", evidence.metrics)
        self.assertIn("2024", evidence.metrics)
        self.assertIn("DHL Group", evidence.entities)
        self.assertIn("financial", evidence.signal_tags)
        self.assertIn("technology", evidence.signal_tags)
        self.assertIn("claim_sentences", evidence.metadata)

    def test_visual_assets_are_deduplicated_and_ranked(self) -> None:
        parsed = {
            "company_id": "dhl",
            "role": "receiver",
            "source_pdf": "dhl.pdf",
            "chunks": [],
            "images": [
                {
                    "image_id": "i1",
                    "asset_type": "logo",
                    "vlm_caption": "dhl group logo",
                    "classification_source": "vlm",
                    "path": "images/logo1.png",
                    "width": 141,
                    "height": 40,
                    "source": {"source_pdf": "dhl.pdf", "page_number": 1},
                    "metadata": {"vlm_classifier_score": 0.97},
                },
                {
                    "image_id": "i2",
                    "asset_type": "logo",
                    "vlm_caption": "dhl group logo",
                    "classification_source": "vlm",
                    "path": "images/logo2.png",
                    "width": 141,
                    "height": 40,
                    "source": {"source_pdf": "dhl.pdf", "page_number": 2},
                    "metadata": {"vlm_classifier_score": 0.96},
                },
            ],
        }

        profile = curate_company_context(parsed, max_assets=10)

        self.assertEqual(len(profile.visual_assets), 1)
        self.assertEqual(profile.visual_assets[0].asset_type, "logo")
        self.assertEqual(profile.visual_assets[0].selected_for, "receiver_logo")

    def test_clean_asset_text_limits_repeated_words(self) -> None:
        self.assertEqual(clean_asset_text("a group of people self self self self"), "a group of people self self")


if __name__ == "__main__":
    unittest.main()
