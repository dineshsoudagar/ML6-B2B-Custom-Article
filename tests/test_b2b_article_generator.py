from __future__ import annotations

import unittest

from app.schemas.b2b_article import ArticleLayoutConstraints
from app.services.b2b_article_generator import (
    apply_llm_evidence_rerank_response,
    build_article_prompt_payload,
    build_prompt_opportunity_map,
    generate_articles,
    generate_prompt_article,
    generated_article_to_markdown,
    normalize_generated_article,
    select_opportunity_topics,
)


def sample_sender_profile() -> dict:
    return {
        "company_id": "sap",
        "role": "sender",
        "source_pdf": "sap.pdf",
        "sections": [{"category": "offerings", "evidence_ids": ["s1"]}],
        "evidence": [
            {
                "evidence_id": "s1",
                "text": "SAP Predictive Replenishment supports automatic ordering by using forecasted demand.",
                "source": {"source_pdf": "sap.pdf", "page_number": 11},
                "categories": ["offerings"],
                "summary": "SAP Predictive Replenishment supports automatic ordering.",
                "evidence_type": "capability",
                "metrics": [],
                "entities": ["SAP Predictive Replenishment"],
                "signal_tags": ["capability", "technology"],
            }
        ],
        "visual_assets": [
            {
                "asset_id": "sender_asset_1",
                "asset_type": "logo",
                "selected_for": "sender_logo",
                "caption": "SAP logo",
                "path": "images/sap.png",
                "score": 1.0,
                "source": {"source_pdf": "sap.pdf", "page_number": 1},
            },
            {
                "asset_id": "sender_asset_2",
                "asset_type": "chart_or_diagram",
                "selected_for": "supporting_visual",
                "caption": "SAP capability chart",
                "path": "images/sap-chart.png",
                "score": 0.9,
                "source": {"source_pdf": "sap.pdf", "page_number": 5},
            }
        ],
    }


def sample_receiver_profile() -> dict:
    return {
        "company_id": "dhl",
        "role": "receiver",
        "source_pdf": "dhl.pdf",
        "sections": [{"category": "challenges", "evidence_ids": ["r1"]}],
        "evidence": [
            {
                "evidence_id": "r1",
                "text": "DHL reports labor shortages and operational pressure in a tense logistics market.",
                "source": {"source_pdf": "dhl.pdf", "page_number": 123},
                "categories": ["challenges"],
                "summary": "DHL reports labor shortages and operational pressure.",
                "evidence_type": "pain_point",
                "metrics": [],
                "entities": ["DHL"],
                "signal_tags": ["pain_point", "operations"],
            }
        ],
        "visual_assets": [
            {
                "asset_id": "receiver_asset_1",
                "asset_type": "logo",
                "selected_for": "receiver_logo",
                "caption": "DHL logo",
                "path": "images/dhl.png",
                "score": 1.0,
                "source": {"source_pdf": "dhl.pdf", "page_number": 1},
            },
            {
                "asset_id": "receiver_asset_2",
                "asset_type": "people_photo",
                "selected_for": "supporting_visual",
                "caption": "DHL logistics operations",
                "path": "images/dhl-ops.png",
                "score": 0.7,
                "source": {"source_pdf": "dhl.pdf", "page_number": 12},
            }
        ],
    }


def sample_opportunity_map() -> dict:
    return {
        "sender_id": "sap",
        "receiver_id": "dhl",
        "sender_source_pdf": "sap.pdf",
        "receiver_source_pdf": "dhl.pdf",
        "opportunity_topics": [
            {
                "topic_id": "topic_01_automation",
                "rank": 1,
                "selected_for_article": True,
                "title": "Automate Replenishment to Offset Labor Shortages",
                "receiver_problem": "DHL faces labor shortages and operational pressure.",
                "sender_capability": "SAP supports automatic replenishment ordering.",
                "business_impact": "Reduce manual workload in routine supply chain tasks.",
                "why_now": "Labor pressure is visible in receiver evidence.",
                "article_angle": "How SAP automation supports DHL logistics pressure.",
                "sender_evidence_ids": ["s1"],
                "receiver_evidence_ids": ["r1"],
                "recommended_sender_assets": [
                    {"asset_id": "sender_asset_1", "role": "sender", "usage": "logo", "reason": "Brand context"}
                ],
                "recommended_receiver_assets": [
                    {"asset_id": "receiver_asset_1", "role": "receiver", "usage": "logo", "reason": "Brand context"}
                ],
            },
            {
                "topic_id": "topic_02_reserve",
                "rank": 2,
                "selected_for_article": False,
                "title": "Reserve Topic",
                "sender_evidence_ids": ["s1"],
                "receiver_evidence_ids": ["r1"],
                "recommended_sender_assets": [],
                "recommended_receiver_assets": [],
            },
        ],
    }


class B2BArticleGeneratorTests(unittest.TestCase):
    def test_select_opportunity_topics_defaults_to_article_candidates(self) -> None:
        selected = select_opportunity_topics(sample_opportunity_map())

        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["topic_id"], "topic_01_automation")

    def test_prompt_payload_resolves_topic_evidence_and_assets(self) -> None:
        opportunity_map = sample_opportunity_map()
        payload = build_article_prompt_payload(
            opportunity_map=opportunity_map,
            sender_profile=sample_sender_profile(),
            receiver_profile=sample_receiver_profile(),
            topic=opportunity_map["opportunity_topics"][0],
            constraints=ArticleLayoutConstraints(template_id="newsletter_v1"),
        )

        self.assertEqual(payload["sender_evidence"][0]["evidence_id"], "s1")
        self.assertEqual(payload["receiver_evidence"][0]["evidence_id"], "r1")
        self.assertEqual(payload["article_brief"]["article_id"], "topic_01_automation")
        self.assertEqual(payload["evidence_selection"]["strategy"], "query_aware_structured_ranking_v1")
        self.assertTrue(payload["evidence_selection"]["sender"][0]["pinned_from_topic"])
        self.assertEqual(payload["sender_evidence"][0]["evidence_type"], "capability")
        self.assertIn("technology", payload["sender_evidence"][0]["signal_tags"])
        self.assertEqual(payload["assets"][0]["asset_id"], "sender_asset_1")
        self.assertIn("description", payload["assets"][0])
        self.assertIn("description_source", payload["assets"][0])
        self.assertNotIn("technical_description", payload["assets"][0])
        self.assertNotIn("source_context", payload["assets"][0])

    def test_prompt_payload_reranks_all_curated_evidence_for_article_query(self) -> None:
        opportunity_map = sample_opportunity_map()
        sender_profile = sample_sender_profile()
        receiver_profile = sample_receiver_profile()
        sender_profile["evidence"].append(
            {
                "evidence_id": "s2",
                "text": "SAP Business AI can reduce manual logistics workload by automating document handling.",
                "source": {"source_pdf": "sap.pdf", "page_number": 17},
                "categories": ["value_propositions", "technologies"],
                "summary": "SAP Business AI reduces manual logistics workload.",
                "evidence_type": "outcome",
                "metrics": [],
                "entities": ["SAP Business AI"],
                "signal_tags": ["technology", "outcome", "capability"],
                "score": 4.0,
            }
        )
        receiver_profile["evidence"].append(
            {
                "evidence_id": "r2",
                "text": "DHL logistics teams face manual workload pressure in transport and warehouse operations.",
                "source": {"source_pdf": "dhl.pdf", "page_number": 44},
                "categories": ["challenges", "operations"],
                "summary": "DHL faces manual workload pressure in logistics operations.",
                "evidence_type": "pain_point",
                "metrics": [],
                "entities": ["DHL"],
                "signal_tags": ["pain_point", "operations"],
                "score": 4.0,
            }
        )

        payload = build_article_prompt_payload(
            opportunity_map=opportunity_map,
            sender_profile=sender_profile,
            receiver_profile=receiver_profile,
            topic=opportunity_map["opportunity_topics"][0],
            constraints=ArticleLayoutConstraints(template_id="newsletter_v1"),
        )

        self.assertIn("s2", payload["topic"]["sender_evidence_ids"])
        self.assertIn("r2", payload["topic"]["receiver_evidence_ids"])
        self.assertIn("s2", {item["evidence_id"] for item in payload["sender_evidence"]})
        self.assertIn("r2", {item["evidence_id"] for item in payload["receiver_evidence"]})

    def test_llm_evidence_rerank_response_updates_selected_evidence(self) -> None:
        opportunity_map = sample_opportunity_map()
        sender_profile = sample_sender_profile()
        receiver_profile = sample_receiver_profile()
        sender_profile["evidence"].append(
            {
                "evidence_id": "s2",
                "text": "SAP Business AI can reduce manual logistics workload by automating document handling.",
                "source": {"source_pdf": "sap.pdf", "page_number": 17},
                "categories": ["value_propositions", "technologies"],
                "summary": "SAP Business AI reduces manual logistics workload.",
                "evidence_type": "outcome",
                "metrics": [],
                "entities": ["SAP Business AI"],
                "signal_tags": ["technology", "outcome", "capability"],
                "score": 4.0,
            }
        )
        receiver_profile["evidence"].append(
            {
                "evidence_id": "r2",
                "text": "DHL logistics teams face manual workload pressure in transport and warehouse operations.",
                "source": {"source_pdf": "dhl.pdf", "page_number": 44},
                "categories": ["challenges", "operations"],
                "summary": "DHL faces manual workload pressure in logistics operations.",
                "evidence_type": "pain_point",
                "metrics": [],
                "entities": ["DHL"],
                "signal_tags": ["pain_point", "operations"],
                "score": 4.0,
            }
        )
        payload = build_article_prompt_payload(
            opportunity_map=opportunity_map,
            sender_profile=sender_profile,
            receiver_profile=receiver_profile,
            topic=opportunity_map["opportunity_topics"][0],
            constraints=ArticleLayoutConstraints(template_id="newsletter_v1"),
        )

        reranked = apply_llm_evidence_rerank_response(
            payload,
            sender_profile=sender_profile,
            receiver_profile=receiver_profile,
            rerank_response={
                "selected_sender_evidence": [
                    {"evidence_id": "s2", "relevance_score": 9.4, "usage": "primary_capability", "reason": "Directly supports the prompt."}
                ],
                "selected_receiver_evidence": [
                    {"evidence_id": "r2", "relevance_score": 9.0, "usage": "primary_problem", "reason": "Directly supports the receiver problem."}
                ],
                "coverage_warnings": ["No quantified workload reduction metric is available."],
            },
        )

        self.assertEqual(reranked["evidence_selection"]["strategy"], "unsloth_evidence_rerank_v1")
        self.assertEqual(reranked["topic"]["sender_evidence_ids"], ("s2",))
        self.assertEqual(reranked["topic"]["receiver_evidence_ids"], ("r2",))
        self.assertEqual([item["evidence_id"] for item in reranked["sender_evidence"]], ["s2"])
        self.assertEqual([item["evidence_id"] for item in reranked["receiver_evidence"]], ["r2"])
        self.assertEqual(reranked["evidence_selection"]["sender"][0]["usage"], "primary_capability")
        self.assertIn("No quantified workload reduction metric", reranked["coverage_warnings"][0])

    def test_llm_evidence_rerank_response_rejects_unknown_ids(self) -> None:
        opportunity_map = sample_opportunity_map()
        sender_profile = sample_sender_profile()
        receiver_profile = sample_receiver_profile()
        payload = build_article_prompt_payload(
            opportunity_map=opportunity_map,
            sender_profile=sender_profile,
            receiver_profile=receiver_profile,
            topic=opportunity_map["opportunity_topics"][0],
            constraints=ArticleLayoutConstraints(template_id="newsletter_v1"),
        )

        reranked = apply_llm_evidence_rerank_response(
            payload,
            sender_profile=sender_profile,
            receiver_profile=receiver_profile,
            rerank_response={
                "selected_sender_evidence": [{"evidence_id": "made_up_sender_id", "reason": "bad"}],
                "selected_receiver_evidence": [{"evidence_id": "made_up_receiver_id", "reason": "bad"}],
            },
        )

        self.assertEqual(reranked["topic"]["sender_evidence_ids"], ("s1",))
        self.assertEqual(reranked["topic"]["receiver_evidence_ids"], ("r1",))
        self.assertTrue(
            any("Ignored unknown sender evidence id" in warning for warning in reranked["evidence_rerank_warnings"])
        )
        self.assertTrue(
            any("kept deterministic fallback" in warning for warning in reranked["evidence_rerank_warnings"])
        )

    def test_mock_provider_generates_article_for_selected_topic(self) -> None:
        articles = generate_articles(
            opportunity_map=sample_opportunity_map(),
            sender_profile=sample_sender_profile(),
            receiver_profile=sample_receiver_profile(),
            provider="mock",
        )

        self.assertEqual(len(articles), 1)
        self.assertEqual(articles[0].topic_id, "topic_01_automation")
        self.assertEqual(len(articles[0].article.body_blocks), 3)
        self.assertEqual(len(articles[0].article.selling_points), 3)
        self.assertTrue(articles[0].sources)
        self.assertEqual({asset.role for asset in articles[0].assets}, {"sender", "receiver"})
        self.assertGreaterEqual(len(articles[0].assets), 3)
        self.assertEqual(articles[0].contact.source, "placeholder")
        self.assertEqual(articles[0].contact.email, "contact@sap.example.com")

    def test_prompt_opportunity_map_selects_relevant_evidence(self) -> None:
        prompt = "Write about labor shortages and automatic replenishment for DHL operations."

        opportunity_map = build_prompt_opportunity_map(
            sender_profile=sample_sender_profile(),
            receiver_profile=sample_receiver_profile(),
            article_prompt=prompt,
            evidence_count=4,
        )
        topic = opportunity_map["opportunity_topics"][0]

        self.assertEqual(opportunity_map["generation_mode"], "human_prompt")
        self.assertEqual(topic["topic_id"], "custom_prompt")
        self.assertTrue(topic["selected_for_article"])
        self.assertEqual(topic["human_prompt"], prompt)
        self.assertIn("s1", topic["sender_evidence_ids"])
        self.assertIn("r1", topic["receiver_evidence_ids"])
        self.assertTrue(topic["recommended_sender_assets"])
        self.assertTrue(topic["recommended_receiver_assets"])

    def test_prompt_article_generates_exactly_one_custom_article(self) -> None:
        prompt = "Write a concise article about labor shortages and automatic replenishment for DHL operations."

        articles = generate_prompt_article(
            article_prompt=prompt,
            sender_profile=sample_sender_profile(),
            receiver_profile=sample_receiver_profile(),
            provider="mock",
        )

        self.assertEqual(len(articles), 1)
        self.assertEqual(articles[0].topic_id, "custom_prompt")
        self.assertEqual(articles[0].topic_rank, 1)
        self.assertEqual(articles[0].human_prompt, prompt)
        self.assertEqual(len(articles[0].article.selling_points), 3)

    def test_normalize_prunes_invalid_model_references(self) -> None:
        opportunity_map = sample_opportunity_map()
        sender_profile = sample_sender_profile()
        receiver_profile = sample_receiver_profile()
        topic = opportunity_map["opportunity_topics"][0]
        prompt_payload = build_article_prompt_payload(
            opportunity_map=opportunity_map,
            sender_profile=sender_profile,
            receiver_profile=receiver_profile,
            topic=topic,
            constraints=ArticleLayoutConstraints(template_id="newsletter_v1"),
        )
        raw = {
            "article": {
                "headline": "A headline with far too many words for this compact newsletter article slot",
                "subheadline": "Subheadline",
                "body_blocks": ["Block one.", "Block two.", "Block three."],
                "pull_quote": "Impact",
                "cta": "Read more",
            },
            "assets": [{"asset_id": "missing", "role": "sender", "usage": "hero", "reason": "bad"}],
            "source_evidence_ids": {"sender": ["s1", "missing"], "receiver": ["missing"]},
            "warnings": [],
        }

        article = normalize_generated_article(
            raw,
            opportunity_map=opportunity_map,
            sender_profile=sender_profile,
            receiver_profile=receiver_profile,
            topic=topic,
            prompt_payload=prompt_payload,
            constraints=ArticleLayoutConstraints(template_id="newsletter_v1"),
            provider="unsloth",
            model="test-model",
        )

        self.assertEqual([source.evidence_id for source in article.sources], ["s1", "r1"])
        self.assertNotIn("missing", {asset.asset_id for asset in article.assets})
        self.assertIn("sender_asset_1", {asset.asset_id for asset in article.assets})
        self.assertIn("receiver_asset_1", {asset.asset_id for asset in article.assets})
        self.assertTrue(any("Removed invalid sender source evidence ids" in warning for warning in article.warnings))
        self.assertTrue(any("Removed invalid sender asset id" in warning for warning in article.warnings))
        self.assertTrue(any("Filled missing selling point" in warning for warning in article.warnings))
        self.assertLessEqual(len(article.article.headline.split()), 12)

    def test_selling_points_are_trimmed_and_fixed_count(self) -> None:
        article = normalize_article_for_test(
            raw_article={
                "headline": "Selling point test",
                "subheadline": "Short",
                "body_blocks": ["Block one.", "Block two.", "Block three."],
                "selling_points": [
                    " ".join(f"advantage{i}" for i in range(30)),
                    "Second concrete advantage for the receiver.",
                    "Third concrete advantage for the receiver.",
                    "Extra point should be removed.",
                ],
                "pull_quote": "Impact",
                "cta": "Read more",
            },
            constraints=ArticleLayoutConstraints(
                template_id="newsletter_v1",
                selling_point_count=3,
                selling_point_max_words=8,
            ),
        )

        self.assertEqual(len(article.article.selling_points), 3)
        self.assertLessEqual(max(len(point.split()) for point in article.article.selling_points), 8)
        self.assertTrue(any("Trimmed extra selling points" in warning for warning in article.warnings))
        self.assertTrue(any("Trimmed selling_points[0]" in warning for warning in article.warnings))

    def test_body_max_words_50_trims_body_blocks(self) -> None:
        article = normalize_article_for_test(
            raw_article={
                "headline": "Compact",
                "subheadline": "Short",
                "body_blocks": [" ".join(f"sender{i}" for i in range(80)), " ".join(f"receiver{i}" for i in range(80))],
                "pull_quote": "Impact",
                "cta": "Read more",
            },
            constraints=ArticleLayoutConstraints(template_id="newsletter_v1", body_block_count=2, body_max_words=50),
        )

        body_words = sum(len(block.split()) for block in article.article.body_blocks)
        self.assertLessEqual(body_words, 50)
        self.assertTrue(any("Trimmed body_blocks" in warning for warning in article.warnings))

    def test_body_max_words_500_allows_longer_output(self) -> None:
        long_block = " ".join(f"word{i}" for i in range(120))
        article = normalize_article_for_test(
            raw_article={
                "headline": "Longer",
                "subheadline": "Still within budget",
                "body_blocks": [long_block],
                "pull_quote": "Impact",
                "cta": "Read more",
            },
            constraints=ArticleLayoutConstraints(template_id="newsletter_v1", body_block_count=1, body_max_words=500),
        )

        self.assertEqual(len(article.article.body_blocks[0].split()), 120)
        self.assertFalse(any("Trimmed body_blocks" in warning for warning in article.warnings))

    def test_logo_fallback_behavior_emits_warning(self) -> None:
        sender_profile = sample_sender_profile()
        sender_profile["visual_assets"][0]["asset_type"] = "chart_or_diagram"
        sender_profile["visual_assets"][0]["selected_for"] = "hero_visual"
        article = normalize_article_for_test(sender_profile=sender_profile)

        self.assertTrue(any("sender visual asset as logo fallback" in warning for warning in article.warnings))
        self.assertIn("sender_logo_fallback", {asset.usage for asset in article.assets})

    def test_unverified_logo_candidate_is_removed(self) -> None:
        sender_profile = sample_sender_profile()
        sender_profile["visual_assets"][0]["caption"] = "SBB CFF FFS logo"
        sender_profile["visual_assets"][0]["path"] = "images/sbb.png"
        article = normalize_article_for_test(sender_profile=sender_profile)

        self.assertTrue(any("Rejected sender logo candidate sender_asset_1" in warning for warning in article.warnings))
        self.assertTrue(any("Removed unverified sender logo asset" in warning for warning in article.warnings))
        self.assertNotIn("sender_logo", {asset.usage for asset in article.assets})

    def test_markdown_contains_rendered_images_and_contact_block(self) -> None:
        article = generate_articles(
            opportunity_map=sample_opportunity_map(),
            sender_profile=sample_sender_profile(),
            receiver_profile=sample_receiver_profile(),
            provider="mock",
        )[0]

        markdown = generated_article_to_markdown(article)

        self.assertIn("![SAP logo](images/sap.png)", markdown)
        self.assertIn("![DHL logo](images/dhl.png)", markdown)
        self.assertIn("## Why DHL Should Consider SAP", markdown)
        self.assertIn("- DHL gets a practical answer", markdown)
        self.assertIn("## Contact", markdown)
        self.assertIn("contact@sap.example.com", markdown)


def normalize_article_for_test(
    *,
    raw_article: dict | None = None,
    sender_profile: dict | None = None,
    receiver_profile: dict | None = None,
    constraints: ArticleLayoutConstraints | None = None,
):
    opportunity_map = sample_opportunity_map()
    sender_profile = sender_profile or sample_sender_profile()
    receiver_profile = receiver_profile or sample_receiver_profile()
    topic = opportunity_map["opportunity_topics"][0]
    constraints = constraints or ArticleLayoutConstraints(template_id="newsletter_v1")
    prompt_payload = build_article_prompt_payload(
        opportunity_map=opportunity_map,
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        topic=topic,
        constraints=constraints,
    )
    raw = {
        "article": raw_article
        or {
            "headline": "Headline",
            "subheadline": "Subheadline",
            "body_blocks": ["Block one.", "Block two.", "Block three."],
            "pull_quote": "Impact",
            "cta": "Read more",
        },
        "assets": [],
        "source_evidence_ids": {"sender": ["s1"], "receiver": ["r1"]},
        "warnings": [],
    }
    return normalize_generated_article(
        raw,
        opportunity_map=opportunity_map,
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        topic=topic,
        prompt_payload=prompt_payload,
        constraints=constraints,
        provider="unsloth",
        model="test-model",
    )


if __name__ == "__main__":
    unittest.main()
