from __future__ import annotations

import unittest

from app.services.b2b_opportunity_matcher import (
    build_evidence_packs,
    match_b2b_opportunities,
    normalize_pair_opportunity_report,
    parse_openai_compatible_response,
)


def sample_sender_profile() -> dict:
    return {
        "company_id": "sap",
        "role": "sender",
        "source_pdf": "sap.pdf",
        "sections": [
            {"category": "offerings", "evidence_ids": ["s1", "s2"]},
            {"category": "use_cases", "evidence_ids": ["s3"]},
            {"category": "value_propositions", "evidence_ids": ["s4"]},
            {"category": "technologies", "evidence_ids": ["s5"]},
            {"category": "proof_points", "evidence_ids": ["s6"]},
            {"category": "governance", "evidence_ids": ["s7"]},
        ],
        "evidence": [
            {
                "evidence_id": "s1",
                "text": "SAP Business AI offers cloud solutions for supply chain automation and logistics planning.",
                "source": {"source_pdf": "sap.pdf", "page_number": 8},
                "categories": ["offerings"],
                "score": 10,
            },
            {
                "evidence_id": "s2",
                "text": "SAP provides enterprise integration capabilities for business data and generative AI services.",
                "source": {"source_pdf": "sap.pdf", "page_number": 13},
                "categories": ["offerings"],
                "score": 9,
            },
            {
                "evidence_id": "s3",
                "text": "SAP Predictive Replenishment supports automated ordering and demand forecasting.",
                "source": {"source_pdf": "sap.pdf", "page_number": 11},
                "categories": ["use_cases"],
                "score": 9,
            },
            {
                "evidence_id": "s4",
                "text": "SAP automation can reduce manual processing costs and improve operational productivity.",
                "source": {"source_pdf": "sap.pdf", "page_number": 10},
                "categories": ["value_propositions"],
                "score": 9,
            },
            {
                "evidence_id": "s5",
                "text": "SAP analytics and AI launchpad provide data, model, and integration capabilities.",
                "source": {"source_pdf": "sap.pdf", "page_number": 18},
                "categories": ["technologies"],
                "score": 8,
            },
            {
                "evidence_id": "s6",
                "text": "SAP reports customer productivity gains and measurable value from AI adoption.",
                "source": {"source_pdf": "sap.pdf", "page_number": 3},
                "categories": ["proof_points"],
                "score": 7,
            },
            {
                "evidence_id": "s7",
                "text": "SAP emphasizes responsible AI, privacy, security, and governance principles.",
                "source": {"source_pdf": "sap.pdf", "page_number": 23},
                "categories": ["governance"],
                "score": 7,
            },
        ],
        "visual_assets": [
            {"asset_id": "sender_asset_1", "asset_type": "logo", "selected_for": "sender_logo", "caption": "sap logo"}
        ],
    }


def sample_receiver_profile() -> dict:
    return {
        "company_id": "dhl",
        "role": "receiver",
        "source_pdf": "dhl.pdf",
        "sections": [
            {"category": "challenges", "evidence_ids": ["r1", "r2"]},
            {"category": "operations", "evidence_ids": ["r3"]},
            {"category": "strategy_initiatives", "evidence_ids": ["r4"]},
            {"category": "technologies", "evidence_ids": ["r5"]},
            {"category": "sustainability", "evidence_ids": ["r6"]},
            {"category": "financials", "evidence_ids": ["r7"]},
        ],
        "evidence": [
            {
                "evidence_id": "r1",
                "text": "DHL faces supply chain complexity, labor shortages, fuel costs, and logistics risk pressure.",
                "source": {"source_pdf": "dhl.pdf", "page_number": 123},
                "categories": ["challenges"],
                "score": 10,
            },
            {
                "evidence_id": "r2",
                "text": "DHL needs flexible logistics operations for volatile economic conditions and customer demand.",
                "source": {"source_pdf": "dhl.pdf", "page_number": 5},
                "categories": ["challenges"],
                "score": 9,
            },
            {
                "evidence_id": "r3",
                "text": "DHL operations include transport, warehouses, sorting facilities, freight, and delivery networks.",
                "source": {"source_pdf": "dhl.pdf", "page_number": 38},
                "categories": ["operations"],
                "score": 9,
            },
            {
                "evidence_id": "r4",
                "text": "DHL Strategy 2030 focuses on automation, digital customer solutions, growth, and sustainability.",
                "source": {"source_pdf": "dhl.pdf", "page_number": 115},
                "categories": ["strategy_initiatives"],
                "score": 9,
            },
            {
                "evidence_id": "r5",
                "text": "DHL uses digital solutions, data protection, cybersecurity, and automation across its network.",
                "source": {"source_pdf": "dhl.pdf", "page_number": 115},
                "categories": ["technologies"],
                "score": 8,
            },
            {
                "evidence_id": "r6",
                "text": "DHL has decarbonization targets and greenhouse gas emissions reduction goals.",
                "source": {"source_pdf": "dhl.pdf", "page_number": 73},
                "categories": ["sustainability"],
                "score": 8,
            },
            {
                "evidence_id": "r7",
                "text": "DHL prioritizes cost discipline, EBIT performance, investment, and revenue growth.",
                "source": {"source_pdf": "dhl.pdf", "page_number": 33},
                "categories": ["financials"],
                "score": 7,
            },
        ],
        "visual_assets": [
            {"asset_id": "receiver_asset_1", "asset_type": "logo", "selected_for": "receiver_logo", "caption": "dhl logo"}
        ],
    }


class B2BOpportunityMatcherTests(unittest.TestCase):
    def test_build_evidence_packs_pairs_receiver_challenges_with_sender_capabilities(self) -> None:
        packs = build_evidence_packs(
            sender_profile=sample_sender_profile(),
            receiver_profile=sample_receiver_profile(),
            max_evidence_per_pack=2,
            candidate_count=10,
        )

        self.assertEqual(len(packs), 10)
        self.assertTrue(any("challenges" in pack.receiver_categories for pack in packs))
        self.assertTrue(any("offerings" in pack.sender_categories or "use_cases" in pack.sender_categories for pack in packs))
        self.assertTrue(all(pack.sender_evidence_ids for pack in packs))
        self.assertTrue(all(pack.receiver_evidence_ids for pack in packs))

    def test_invalid_roles_are_rejected(self) -> None:
        sender = dict(sample_sender_profile())
        sender["role"] = "receiver"

        with self.assertRaises(ValueError):
            match_b2b_opportunities(sender_profile=sender, receiver_profile=sample_receiver_profile(), provider="mock")

    def test_mock_provider_outputs_top_10_and_marks_top_5(self) -> None:
        report = match_b2b_opportunities(
            sender_profile=sample_sender_profile(),
            receiver_profile=sample_receiver_profile(),
            provider="mock",
        )

        self.assertEqual(len(report.opportunity_topics), 10)
        self.assertEqual(sum(1 for topic in report.opportunity_topics if topic.selected_for_article), 5)
        self.assertEqual([topic.rank for topic in report.opportunity_topics], list(range(1, 11)))
        self.assertTrue(all(topic.sender_evidence_ids and topic.receiver_evidence_ids for topic in report.opportunity_topics))

    def test_normalize_prunes_invalid_llm_references(self) -> None:
        sender = sample_sender_profile()
        receiver = sample_receiver_profile()
        packs = build_evidence_packs(
            sender_profile=sender,
            receiver_profile=receiver,
            max_evidence_per_pack=2,
            candidate_count=10,
        )
        raw = {
            "opportunity_topics": [
                {
                    "topic_id": "bad_refs",
                    "evidence_pack_id": packs[0].pack_id,
                    "rank": 1,
                    "selected_for_article": True,
                    "title": "Bad refs",
                    "receiver_problem": "Receiver problem.",
                    "sender_capability": "Sender capability.",
                    "business_impact": "Impact.",
                    "why_now": "Now.",
                    "article_angle": "Angle.",
                    "sender_evidence_ids": ["s1", "missing_sender"],
                    "receiver_evidence_ids": ["r1", "missing_receiver"],
                    "recommended_sender_assets": [{"asset_id": "missing_asset", "usage": "hero", "reason": "bad"}],
                    "recommended_receiver_assets": [{"asset_id": "receiver_asset_1", "usage": "logo", "reason": "ok"}],
                    "score": {
                        "total": 30,
                        "receiver_need": 8,
                        "sender_fit": 8,
                        "evidence_strength": 6,
                        "asset_support": 1,
                        "rationale": "test",
                    },
                    "confidence": "high",
                }
            ],
            "warnings": [],
        }

        report = normalize_pair_opportunity_report(
            raw,
            sender_profile=sender,
            receiver_profile=receiver,
            evidence_packs=packs,
            provider="mock",
            model="mock",
            prompt_payload={
                "sender": {"company_id": "sap", "assets": []},
                "receiver": {"company_id": "dhl", "assets": []},
                "evidence_packs": [],
            },
        )

        self.assertEqual(report.opportunity_topics[0].sender_evidence_ids, ("s1",))
        self.assertEqual(report.opportunity_topics[0].receiver_evidence_ids, ("r1",))
        self.assertTrue(any("Removed invalid sender evidence ids" in warning for warning in report.warnings))
        self.assertTrue(any("Removed invalid sender asset ids" in warning for warning in report.warnings))

    def test_parse_openai_response_returns_none_for_malformed_tool_json(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "tool_calls": [
                            {
                                "function": {
                                    "arguments": '{"opportunity_topics": [{"title": "unfinished}'
                                }
                            }
                        ]
                    }
                }
            ]
        }

        self.assertIsNone(parse_openai_compatible_response(payload))

    def test_parse_openai_response_extracts_wrapped_json_content(self) -> None:
        payload = {
            "choices": [
                {
                    "message": {
                        "content": 'Here is the JSON:\n```json\n{"opportunity_topics": [], "warnings": []}\n```'
                    }
                }
            ]
        }

        parsed = parse_openai_compatible_response(payload)

        self.assertEqual(parsed, {"opportunity_topics": [], "warnings": []})


if __name__ == "__main__":
    unittest.main()
