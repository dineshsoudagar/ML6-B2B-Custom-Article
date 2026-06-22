from __future__ import annotations

import unittest

from app.services.receiver_intelligence_enricher import (
    build_receiver_prompt_payload,
    enrich_receiver_intelligence,
    extract_json_object,
    normalize_receiver_intelligence,
)


def sample_curated_receiver() -> dict:
    return {
        "company_id": "dhl",
        "role": "receiver",
        "source_pdf": "dhl.pdf",
        "sections": [
            {
                "category": "overview",
                "title": "Overview",
                "description": "Business model context.",
                "evidence_ids": ["e1"],
            },
            {
                "category": "operations",
                "title": "Operations",
                "description": "Operations context.",
                "evidence_ids": ["e2"],
            },
            {
                "category": "challenges",
                "title": "Challenges",
                "description": "Challenge context.",
                "evidence_ids": ["e3"],
            },
            {
                "category": "technologies",
                "title": "Technologies",
                "description": "Technology context.",
                "evidence_ids": ["e4"],
            },
        ],
        "evidence": [
            {
                "evidence_id": "e1",
                "text": "DHL is a global logistics group with express, freight, supply chain, e-commerce and parcel services.",
                "source": {"source_pdf": "dhl.pdf", "page_number": 16},
                "categories": ["overview"],
            },
            {
                "evidence_id": "e2",
                "text": "DHL operations include transport, warehouses, sorting facilities and delivery networks.",
                "source": {"source_pdf": "dhl.pdf", "page_number": 38},
                "categories": ["operations"],
            },
            {
                "evidence_id": "e3",
                "text": "Supply chain complexity, labor pressure and fuel costs create operational challenges.",
                "source": {"source_pdf": "dhl.pdf", "page_number": 123},
                "categories": ["challenges"],
            },
            {
                "evidence_id": "e4",
                "text": "DHL uses digital solutions, automation and cybersecurity controls across its network.",
                "source": {"source_pdf": "dhl.pdf", "page_number": 115},
                "categories": ["technologies"],
            },
        ],
        "visual_assets": [
            {
                "asset_id": "asset_00001",
                "asset_type": "logo",
                "selected_for": "receiver_logo",
                "caption": "dhl group logo",
                "description": "",
                "path": "images/logo.png",
                "source": {"source_pdf": "dhl.pdf", "page_number": 1},
            }
        ],
    }


class ReceiverIntelligenceEnricherTests(unittest.TestCase):
    def test_prompt_payload_includes_section_evidence_and_assets(self) -> None:
        payload = build_receiver_prompt_payload(sample_curated_receiver(), max_evidence_per_section=2, max_assets=2)

        self.assertEqual(payload["company_id"], "dhl")
        self.assertEqual(payload["sections"][0]["evidence"][0]["evidence_id"], "e1")
        self.assertEqual(payload["visual_assets"][0]["asset_id"], "asset_00001")

    def test_mock_provider_generates_receiver_intelligence(self) -> None:
        intelligence = enrich_receiver_intelligence(sample_curated_receiver(), provider="mock")

        self.assertEqual(intelligence.company_id, "dhl")
        self.assertEqual(intelligence.provider, "mock")
        self.assertTrue(intelligence.business_model.evidence_ids)
        self.assertIn("e3", intelligence.source_evidence_ids)
        self.assertEqual(intelligence.recommended_assets[0].asset_id, "asset_00001")

    def test_normalize_receiver_intelligence_prunes_invalid_references(self) -> None:
        raw = {
            "business_model": {
                "title": "Business",
                "summary": "DHL is a logistics company.",
                "evidence_ids": ["e1", "bad"],
                "marketing_relevance": "Grounded business context.",
            },
            "core_operations": [],
            "operational_challenges": [],
            "strategic_priorities": [],
            "technology_signals": [],
            "sustainability_context": [],
            "financial_context": [],
            "stakeholders": [],
            "pitch_relevance": [],
            "recommended_assets": [{"asset_id": "missing", "usage": "hero", "reason": "bad"}],
            "source_evidence_ids": ["bad"],
            "warnings": [],
        }

        intelligence = normalize_receiver_intelligence(
            raw,
            curated_profile=sample_curated_receiver(),
            provider="ollama",
            model="mistral-nemo",
        )

        self.assertEqual(intelligence.business_model.evidence_ids, ("e1",))
        self.assertFalse(intelligence.recommended_assets)
        self.assertTrue(any("Removed invalid evidence ids" in warning for warning in intelligence.warnings))

    def test_extract_json_object_from_wrapped_text(self) -> None:
        parsed = extract_json_object("Here is JSON:\n```json\n{\"a\": 1}\n```")

        self.assertEqual(parsed, {"a": 1})


if __name__ == "__main__":
    unittest.main()
