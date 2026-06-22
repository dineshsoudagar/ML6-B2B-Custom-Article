from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Literal

import httpx

from app.schemas.b2b_article import (
    ArticleAsset,
    ArticleAssetRole,
    ArticleBody,
    ArticleContact,
    ArticleLayoutConstraints,
    ArticleSource,
    GeneratedArticle,
    article_asset_from_dict,
    article_json_schema,
    now_utc,
)
from app.services.b2b_opportunity_matcher import (
    DEFAULT_UNSLOTH_API_KEY_ENV,
    DEFAULT_UNSLOTH_BASE_URL,
    DEFAULT_UNSLOTH_MODEL,
    parse_openai_compatible_response,
    response_finish_reason,
)
from app.services.progress import ProgressReporter, progress_iter
from app.services.visual_asset_catalog import (
    curated_asset_record,
    enforce_required_article_assets,
    is_logo_candidate_record,
    logo_validation_result,
    profile_company_id,
    record_with_profile_company_id,
    relative_markdown_path,
)

ArticleProvider = Literal["mock", "unsloth"]

DEFAULT_TEMPLATE_ID = "newsletter_v1"
DEFAULT_ARTICLE_MAX_COMPLETION_TOKENS = 4096
PROMPT_EVIDENCE_MAX_CHARS = 1200
PROMPT_ASSET_MAX_COUNT = 6
PROMPT_DEFAULT_EVIDENCE_COUNT = 4
ARTICLE_EVIDENCE_MAX_PER_ROLE = 6
ARTICLE_RERANK_CANDIDATE_COUNT_PER_ROLE = 20
ARTICLE_RERANK_MAX_COMPLETION_TOKENS = 2048
PROMPT_STOPWORDS = frozenset(
    {
        "about",
        "after",
        "again",
        "also",
        "and",
        "are",
        "article",
        "because",
        "brief",
        "but",
        "can",
        "company",
        "create",
        "draft",
        "for",
        "from",
        "generate",
        "have",
        "how",
        "into",
        "its",
        "make",
        "need",
        "needs",
        "only",
        "our",
        "that",
        "the",
        "their",
        "this",
        "use",
        "using",
        "with",
        "write",
        "you",
        "your",
    }
)


class B2BArticleGenerationError(RuntimeError):
    pass


def generate_articles_from_files(
    *,
    opportunity_map_path: Path,
    sender_curated_path: Path,
    receiver_curated_path: Path,
    provider: ArticleProvider = "mock",
    base_url: str = DEFAULT_UNSLOTH_BASE_URL,
    model: str = DEFAULT_UNSLOTH_MODEL,
    api_key_env: str = DEFAULT_UNSLOTH_API_KEY_ENV,
    template_id: str = DEFAULT_TEMPLATE_ID,
    constraints: ArticleLayoutConstraints | None = None,
    topic_ids: tuple[str, ...] = (),
    ranks: tuple[int, ...] = (),
    top_n: int | None = None,
    all_topics: bool = False,
    timeout: float = 600.0,
    temperature: float = 0.2,
    max_completion_tokens: int = DEFAULT_ARTICLE_MAX_COMPLETION_TOKENS,
    prompt_output_dir: Path | None = None,
    progress: ProgressReporter | None = None,
) -> tuple[GeneratedArticle, ...]:
    opportunity_map = json.loads(opportunity_map_path.read_text(encoding="utf-8"))
    sender_profile = json.loads(sender_curated_path.read_text(encoding="utf-8"))
    receiver_profile = json.loads(receiver_curated_path.read_text(encoding="utf-8"))
    return generate_articles(
        opportunity_map=opportunity_map,
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        provider=provider,
        base_url=base_url,
        model=model,
        api_key_env=api_key_env,
        template_id=template_id,
        constraints=constraints,
        topic_ids=topic_ids,
        ranks=ranks,
        top_n=top_n,
        all_topics=all_topics,
        timeout=timeout,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        prompt_output_dir=prompt_output_dir,
        progress=progress,
    )


def generate_prompt_article_from_files(
    *,
    article_prompt: str,
    sender_curated_path: Path,
    receiver_curated_path: Path,
    provider: ArticleProvider = "mock",
    base_url: str = DEFAULT_UNSLOTH_BASE_URL,
    model: str = DEFAULT_UNSLOTH_MODEL,
    api_key_env: str = DEFAULT_UNSLOTH_API_KEY_ENV,
    template_id: str = DEFAULT_TEMPLATE_ID,
    constraints: ArticleLayoutConstraints | None = None,
    prompt_evidence_count: int = PROMPT_DEFAULT_EVIDENCE_COUNT,
    timeout: float = 600.0,
    temperature: float = 0.2,
    max_completion_tokens: int = DEFAULT_ARTICLE_MAX_COMPLETION_TOKENS,
    prompt_output_dir: Path | None = None,
    progress: ProgressReporter | None = None,
) -> tuple[GeneratedArticle, ...]:
    sender_profile = json.loads(sender_curated_path.read_text(encoding="utf-8"))
    receiver_profile = json.loads(receiver_curated_path.read_text(encoding="utf-8"))
    return generate_prompt_article(
        article_prompt=article_prompt,
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        provider=provider,
        base_url=base_url,
        model=model,
        api_key_env=api_key_env,
        template_id=template_id,
        constraints=constraints,
        prompt_evidence_count=prompt_evidence_count,
        timeout=timeout,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        prompt_output_dir=prompt_output_dir,
        progress=progress,
    )


def generate_prompt_article(
    *,
    article_prompt: str,
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
    provider: ArticleProvider = "mock",
    base_url: str = DEFAULT_UNSLOTH_BASE_URL,
    model: str = DEFAULT_UNSLOTH_MODEL,
    api_key_env: str = DEFAULT_UNSLOTH_API_KEY_ENV,
    template_id: str = DEFAULT_TEMPLATE_ID,
    constraints: ArticleLayoutConstraints | None = None,
    prompt_evidence_count: int = PROMPT_DEFAULT_EVIDENCE_COUNT,
    timeout: float = 600.0,
    temperature: float = 0.2,
    max_completion_tokens: int = DEFAULT_ARTICLE_MAX_COMPLETION_TOKENS,
    prompt_output_dir: Path | None = None,
    progress: ProgressReporter | None = None,
) -> tuple[GeneratedArticle, ...]:
    opportunity_map = build_prompt_opportunity_map(
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        article_prompt=article_prompt,
        evidence_count=prompt_evidence_count,
    )
    return generate_articles(
        opportunity_map=opportunity_map,
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        provider=provider,
        base_url=base_url,
        model=model,
        api_key_env=api_key_env,
        template_id=template_id,
        constraints=constraints,
        topic_ids=("custom_prompt",),
        timeout=timeout,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        prompt_output_dir=prompt_output_dir,
        progress=progress,
    )


def build_prompt_opportunity_map(
    *,
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
    article_prompt: str,
    evidence_count: int = PROMPT_DEFAULT_EVIDENCE_COUNT,
) -> dict[str, Any]:
    prompt = clean_text(article_prompt)
    if not prompt:
        raise ValueError("article_prompt must not be empty.")

    sender_evidence_ids = select_prompt_evidence_ids(
        sender_profile,
        article_prompt=prompt,
        max_count=evidence_count,
    )
    receiver_evidence_ids = select_prompt_evidence_ids(
        receiver_profile,
        article_prompt=prompt,
        max_count=evidence_count,
    )
    title = prompt_topic_title(prompt)
    return {
        "schema_name": "b2b_prompt_opportunity_map_v1",
        "sender_id": sender_profile.get("company_id"),
        "receiver_id": receiver_profile.get("company_id"),
        "sender_source_pdf": sender_profile.get("source_pdf"),
        "receiver_source_pdf": receiver_profile.get("source_pdf"),
        "generation_mode": "human_prompt",
        "opportunity_topics": [
            {
                "topic_id": "custom_prompt",
                "rank": 1,
                "selected_for_article": True,
                "title": title,
                "receiver_problem": prompt,
                "sender_capability": "Use the cited sender capabilities most relevant to the human article brief.",
                "business_impact": "Tailored business impact based on the human article brief and cited evidence.",
                "why_now": "Human-requested tailored article brief.",
                "article_angle": prompt,
                "human_prompt": prompt,
                "confidence": "prompt_driven",
                "sender_evidence_ids": list(sender_evidence_ids),
                "receiver_evidence_ids": list(receiver_evidence_ids),
                "recommended_sender_assets": prompt_asset_recommendations(sender_profile, role="sender"),
                "recommended_receiver_assets": prompt_asset_recommendations(receiver_profile, role="receiver"),
            }
        ],
    }


def generate_articles(
    *,
    opportunity_map: dict[str, Any],
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
    provider: ArticleProvider = "mock",
    base_url: str = DEFAULT_UNSLOTH_BASE_URL,
    model: str = DEFAULT_UNSLOTH_MODEL,
    api_key_env: str = DEFAULT_UNSLOTH_API_KEY_ENV,
    template_id: str = DEFAULT_TEMPLATE_ID,
    constraints: ArticleLayoutConstraints | None = None,
    topic_ids: tuple[str, ...] = (),
    ranks: tuple[int, ...] = (),
    top_n: int | None = None,
    all_topics: bool = False,
    timeout: float = 600.0,
    temperature: float = 0.2,
    max_completion_tokens: int = DEFAULT_ARTICLE_MAX_COMPLETION_TOKENS,
    prompt_output_dir: Path | None = None,
    progress: ProgressReporter | None = None,
) -> tuple[GeneratedArticle, ...]:
    validate_article_inputs(
        opportunity_map=opportunity_map,
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
    )
    topics = select_opportunity_topics(
        opportunity_map,
        topic_ids=topic_ids,
        ranks=ranks,
        top_n=top_n,
        all_topics=all_topics,
    )
    if not topics:
        raise ValueError("No opportunity topics matched the requested article selection.")

    constraints = constraints or ArticleLayoutConstraints(template_id=template_id)
    articles: list[GeneratedArticle] = []
    for topic in progress_iter(progress, topics, desc="Generating article copy", total=len(topics), unit="article"):
        if progress is not None:
            progress.step(f"Preparing article rank {topic.get('rank')}: {topic.get('title') or topic.get('topic_id')}")
        prompt_payload = build_article_prompt_payload(
            opportunity_map=opportunity_map,
            sender_profile=sender_profile,
            receiver_profile=receiver_profile,
            topic=topic,
            constraints=constraints,
        )
        if provider == "mock":
            raw_output = build_mock_article(prompt_payload)
        elif provider == "unsloth":
            prompt_payload = rerank_article_evidence_with_unsloth(
                prompt_payload,
                sender_profile=sender_profile,
                receiver_profile=receiver_profile,
                base_url=base_url,
                model=model,
                api_key_env=api_key_env,
                timeout=timeout,
            )
            prompt = build_article_prompt(prompt_payload)
            if prompt_output_dir is not None:
                write_article_prompt(prompt_payload, prompt_output_dir)
            raw_output = call_unsloth_article(
                prompt,
                constraints=constraints,
                base_url=base_url,
                model=model,
                api_key_env=api_key_env,
                timeout=timeout,
                temperature=temperature,
                max_completion_tokens=max_completion_tokens,
            )
        else:
            raise ValueError(f"Unsupported article provider: {provider}")
        if provider == "mock" and prompt_output_dir is not None:
            write_article_prompt(prompt_payload, prompt_output_dir)

        effective_topic = prompt_payload.get("topic") if isinstance(prompt_payload.get("topic"), dict) else topic
        articles.append(
            normalize_generated_article(
                raw_output,
                opportunity_map=opportunity_map,
                sender_profile=sender_profile,
                receiver_profile=receiver_profile,
                topic=effective_topic,
                prompt_payload=prompt_payload,
                constraints=constraints,
                provider=provider,
                model=model,
            )
        )
    return tuple(articles)


def validate_article_inputs(
    *,
    opportunity_map: dict[str, Any],
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
) -> None:
    if sender_profile.get("role") != "sender":
        raise ValueError("Expected sender_curated profile with role='sender'.")
    if receiver_profile.get("role") != "receiver":
        raise ValueError("Expected receiver_curated profile with role='receiver'.")
    if str(opportunity_map.get("sender_id") or "") != str(sender_profile.get("company_id") or ""):
        raise ValueError("Opportunity map sender_id does not match sender curated profile company_id.")
    if str(opportunity_map.get("receiver_id") or "") != str(receiver_profile.get("company_id") or ""):
        raise ValueError("Opportunity map receiver_id does not match receiver curated profile company_id.")
    if not opportunity_map.get("opportunity_topics"):
        raise ValueError("Opportunity map has no opportunity_topics.")
    if not sender_profile.get("evidence") or not receiver_profile.get("evidence"):
        raise ValueError("Curated profiles must contain evidence records.")


def select_opportunity_topics(
    opportunity_map: dict[str, Any],
    *,
    topic_ids: tuple[str, ...] = (),
    ranks: tuple[int, ...] = (),
    top_n: int | None = None,
    all_topics: bool = False,
) -> tuple[dict[str, Any], ...]:
    topics = [topic for topic in opportunity_map.get("opportunity_topics", []) if isinstance(topic, dict)]
    topics = sorted(topics, key=lambda topic: int_value(topic.get("rank"), 9999))

    if all_topics:
        selected = topics
    elif topic_ids:
        requested = set(topic_ids)
        selected = [topic for topic in topics if str(topic.get("topic_id") or "") in requested]
    elif ranks:
        requested_ranks = set(ranks)
        selected = [topic for topic in topics if int_value(topic.get("rank"), -1) in requested_ranks]
    elif top_n is not None:
        selected = topics[: max(top_n, 0)]
    else:
        selected = [topic for topic in topics if bool(topic.get("selected_for_article"))]

    return tuple(selected)


def select_prompt_evidence_ids(
    profile: dict[str, Any],
    *,
    article_prompt: str,
    max_count: int,
) -> tuple[str, ...]:
    terms = prompt_terms(article_prompt)
    candidates: list[tuple[float, int, str]] = []
    for index, evidence in enumerate(profile.get("evidence", [])):
        if not isinstance(evidence, dict) or not evidence.get("evidence_id"):
            continue
        score = score_prompt_evidence(evidence, terms=terms)
        candidates.append((score, -index, str(evidence.get("evidence_id"))))

    if not candidates:
        return ()
    ranked = sorted(candidates, key=lambda item: (item[0], item[1], item[2]), reverse=True)
    relevant = [evidence_id for score, _index, evidence_id in ranked if score > 0]
    fallback = [evidence_id for _score, _index, evidence_id in ranked]
    selected = relevant or fallback
    return tuple(selected[: max(max_count, 1)])


def build_article_brief(
    *,
    topic: dict[str, Any],
    opportunity_map: dict[str, Any],
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
) -> dict[str, Any]:
    source_prompt = clean_text(str(topic.get("human_prompt") or topic.get("article_angle") or topic.get("title") or ""))
    query_text = article_query_text(topic)
    terms = tuple(sorted(prompt_terms(query_text)))
    return {
        "article_id": str(topic.get("topic_id") or "article"),
        "mode": str(opportunity_map.get("generation_mode") or "auto_opportunity"),
        "topic": clean_text(str(topic.get("title") or "")),
        "target_reader": str(receiver_profile.get("company_id") or opportunity_map.get("receiver_id") or "receiver"),
        "receiver_problem": clean_text(str(topic.get("receiver_problem") or "")),
        "sender_solution_angle": clean_text(str(topic.get("sender_capability") or topic.get("article_angle") or "")),
        "business_impact": clean_text(str(topic.get("business_impact") or "")),
        "why_now": clean_text(str(topic.get("why_now") or "")),
        "source_prompt": source_prompt,
        "query_terms": terms[:24],
        "required_sender_evidence_types": required_evidence_types(role="sender", query_text=query_text),
        "required_receiver_evidence_types": required_evidence_types(role="receiver", query_text=query_text),
        "sender_id": str(sender_profile.get("company_id") or opportunity_map.get("sender_id") or ""),
        "receiver_id": str(receiver_profile.get("company_id") or opportunity_map.get("receiver_id") or ""),
    }


def apply_query_aware_evidence_selection(
    *,
    topic: dict[str, Any],
    opportunity_map: dict[str, Any],
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
    max_count_per_role: int = ARTICLE_EVIDENCE_MAX_PER_ROLE,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    brief = build_article_brief(
        topic=topic,
        opportunity_map=opportunity_map,
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
    )
    candidate_count = max(max_count_per_role, ARTICLE_RERANK_CANDIDATE_COUNT_PER_ROLE)
    sender_candidates = rank_article_evidence(
        sender_profile,
        article_brief=brief,
        role="sender",
        pinned_ids=tuple(str(item) for item in topic.get("sender_evidence_ids", []) if isinstance(item, str)),
        max_count=candidate_count,
    )
    receiver_candidates = rank_article_evidence(
        receiver_profile,
        article_brief=brief,
        role="receiver",
        pinned_ids=tuple(str(item) for item in topic.get("receiver_evidence_ids", []) if isinstance(item, str)),
        max_count=candidate_count,
    )
    sender_ranked = sender_candidates[:max_count_per_role]
    receiver_ranked = receiver_candidates[:max_count_per_role]
    selected_topic = dict(topic)
    selected_topic["sender_evidence_ids"] = [item["evidence_id"] for item in sender_ranked]
    selected_topic["receiver_evidence_ids"] = [item["evidence_id"] for item in receiver_ranked]
    selection = {
        "strategy": "query_aware_structured_ranking_v1",
        "max_count_per_role": max_count_per_role,
        "candidate_count_per_role": candidate_count,
        "sender": sender_ranked,
        "receiver": receiver_ranked,
        "sender_candidates": sender_candidates,
        "receiver_candidates": receiver_candidates,
    }
    return selected_topic, brief, selection


def rank_article_evidence(
    profile: dict[str, Any],
    *,
    article_brief: dict[str, Any],
    role: ArticleAssetRole | str,
    pinned_ids: tuple[str, ...],
    max_count: int,
) -> list[dict[str, Any]]:
    terms = set(article_brief.get("query_terms", ()))
    required_types = set(
        article_brief.get("required_sender_evidence_types" if role == "sender" else "required_receiver_evidence_types", ())
    )
    pinned = set(pinned_ids)
    candidates: list[dict[str, Any]] = []
    for index, evidence in enumerate(profile.get("evidence", [])):
        if not isinstance(evidence, dict) or not evidence.get("evidence_id"):
            continue
        evidence_id = str(evidence.get("evidence_id"))
        score, reasons = score_article_evidence(
            evidence,
            terms=terms,
            required_types=required_types,
            pinned=evidence_id in pinned,
        )
        candidates.append(
            {
                "evidence_id": evidence_id,
                "score": round(score, 3),
                "reason": "; ".join(reasons) or "Fallback ranked evidence.",
                "pinned_from_topic": evidence_id in pinned,
                "_index": index,
            }
        )
    ranked = sorted(candidates, key=lambda item: (item["score"], -int(item["_index"]), item["evidence_id"]), reverse=True)
    selected = ranked[: max(max_count, 1)]
    return [{key: value for key, value in item.items() if key != "_index"} for item in selected]


def score_article_evidence(
    evidence: dict[str, Any],
    *,
    terms: set[str],
    required_types: set[str],
    pinned: bool,
) -> tuple[float, list[str]]:
    base_score = score_prompt_evidence(evidence, terms=terms)
    reasons: list[str] = []
    score = base_score
    if pinned:
        score += 20
        reasons.append("cited by opportunity topic")
    evidence_type = str(evidence.get("evidence_type") or "")
    signal_tags = {str(item) for item in evidence.get("signal_tags", []) if isinstance(item, str)}
    matched_types = set(filter(None, [evidence_type])).union(signal_tags).intersection(required_types)
    if matched_types:
        score += len(matched_types) * 6
        reasons.append(f"matches required evidence type(s): {', '.join(sorted(matched_types))}")
    if evidence.get("metrics"):
        score += 2
        reasons.append("contains metric(s)")
    if evidence.get("summary"):
        score += 1
        reasons.append("has structured summary")
    if base_score > 0:
        reasons.append("matches article query terms")
    return score, reasons


def article_query_text(topic: dict[str, Any]) -> str:
    return " ".join(
        str(topic.get(field) or "")
        for field in (
            "title",
            "receiver_problem",
            "sender_capability",
            "business_impact",
            "why_now",
            "article_angle",
            "human_prompt",
        )
    )


def required_evidence_types(*, role: ArticleAssetRole | str, query_text: str) -> list[str]:
    normalized = query_text.lower()
    types: list[str] = []
    if role == "sender":
        if any(term in normalized for term in ("ai", "automation", "digital", "data", "cloud", "analytics", "technology")):
            types.extend(("capability", "technology"))
        if any(term in normalized for term in ("reduce", "improve", "save", "efficiency", "productivity", "manual")):
            types.append("outcome")
        types.append("capability")
    else:
        if any(term in normalized for term in ("shortage", "risk", "pressure", "challenge", "cost", "manual", "workload")):
            types.append("pain_point")
        if any(term in normalized for term in ("logistics", "operation", "warehouse", "delivery", "network", "transport")):
            types.append("operations")
        if any(term in normalized for term in ("strategy", "growth", "investment", "transformation")):
            types.append("strategy")
        types.append("pain_point")
    return list(dict.fromkeys(types))


def score_prompt_evidence(evidence: dict[str, Any], *, terms: set[str]) -> float:
    haystack = " ".join(
        str(value or "")
        for value in (
            evidence.get("text"),
            evidence.get("summary"),
            evidence.get("evidence_type"),
            " ".join(str(item) for item in evidence.get("categories", []) if isinstance(item, str)),
            " ".join(str(item) for item in evidence.get("signal_tags", []) if isinstance(item, str)),
            " ".join(str(item) for item in evidence.get("metrics", []) if isinstance(item, str)),
            " ".join(str(item) for item in evidence.get("entities", []) if isinstance(item, str)),
            evidence.get("section_title"),
        )
    ).lower()
    tokens = prompt_terms(haystack)
    overlap = len(tokens & terms)
    phrase_hits = sum(1 for term in terms if term in haystack)
    category_bonus = 1 if evidence.get("categories") else 0
    return float(overlap * 10 + phrase_hits + category_bonus) + float_value(evidence.get("score"))


def prompt_terms(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]{2,}", value.lower())
        if token not in PROMPT_STOPWORDS and not token.isdigit()
    }


def prompt_topic_title(article_prompt: str, *, max_words: int = 12) -> str:
    first_sentence = re.split(r"[.!?]\s+", clean_text(article_prompt), maxsplit=1)[0]
    title = re.sub(
        r"^(write|create|generate|draft)\s+(a|an|the)?\s*(concise|short|tailored|custom)?\s*"
        r"(article|newsletter|pamphlet|brochure|post)?\s*(for|about|on)?\s*",
        "",
        first_sentence,
        flags=re.IGNORECASE,
    ).strip(" -:;,")
    words = (title or first_sentence or "Tailored B2B Article").split()
    return " ".join(words[:max_words]) or "Tailored B2B Article"


def prompt_asset_recommendations(profile: dict[str, Any], *, role: ArticleAssetRole | str, max_count: int = 3) -> list[dict[str, str]]:
    assets = [asset for asset in profile.get("visual_assets", []) if isinstance(asset, dict) and asset.get("asset_id")]
    ranked = sorted(assets, key=prompt_asset_sort_key, reverse=True)
    recommendations: list[dict[str, str]] = []
    company_id = profile_company_id(profile)
    for asset in ranked:
        record = record_with_profile_company_id(curated_asset_record(asset, role=str(role)), profile)
        selected_for = str(record.get("selected_for") or "")
        asset_type = str(record.get("asset_type") or "")
        is_logo_candidate = is_logo_candidate_record(record)
        logo_validation = logo_validation_result(record, company_id=company_id, role=str(role)) if is_logo_candidate else {"verified": False}
        if is_logo_candidate and not logo_validation["verified"]:
            continue
        recommendations.append(
            {
                "asset_id": str(record.get("asset_id") or ""),
                "role": str(role),
                "usage": "logo" if logo_validation["verified"] else (selected_for or "supporting_visual"),
                "reason": (
                    f"Required {role} logo for tailored article context."
                    if logo_validation["verified"]
                    else "Potential supporting visual for the human-prompt article."
                ),
            }
        )
        if len(recommendations) >= max_count:
            break
    return recommendations


def prompt_asset_sort_key(asset: dict[str, Any]) -> tuple[int, int, float, int, str]:
    asset_type = str(asset.get("asset_type") or "").lower()
    selected_for = str(asset.get("selected_for") or "").lower()
    logo_score = 1 if asset_type == "logo" or selected_for.endswith("_logo") else 0
    support_score = 1 if selected_for in {"supporting_visual", "supporting_chart", "sender_product_visual", "receiver_technology_visual"} else 0
    first_page = 1 if int_or_none((asset.get("source") or {}).get("page_number") if isinstance(asset.get("source"), dict) else asset.get("page_number")) == 1 else 0
    return (logo_score, support_score, float_value(asset.get("score")), first_page, str(asset.get("asset_id") or ""))


def build_article_prompt_payload(
    *,
    opportunity_map: dict[str, Any],
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
    topic: dict[str, Any],
    constraints: ArticleLayoutConstraints,
) -> dict[str, Any]:
    sender_evidence_by_id = evidence_lookup(sender_profile)
    receiver_evidence_by_id = evidence_lookup(receiver_profile)
    sender_asset_by_id = asset_lookup(sender_profile)
    receiver_asset_by_id = asset_lookup(receiver_profile)
    selected_topic, article_brief, evidence_selection = apply_query_aware_evidence_selection(
        topic=topic,
        opportunity_map=opportunity_map,
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
    )
    sender_ids = tuple(str(item) for item in selected_topic.get("sender_evidence_ids", []) if isinstance(item, str))
    receiver_ids = tuple(str(item) for item in selected_topic.get("receiver_evidence_ids", []) if isinstance(item, str))

    return {
        "template_id": constraints.template_id,
        "layout_constraints": {
            "headline_max_words": constraints.headline_max_words,
            "subheadline_max_words": constraints.subheadline_max_words,
            "body_block_count": constraints.body_block_count,
            "body_max_words": constraints.body_max_words,
            "selling_point_count": constraints.selling_point_count,
            "selling_point_max_words": constraints.selling_point_max_words,
            "pull_quote_max_words": constraints.pull_quote_max_words,
            "cta_max_words": constraints.cta_max_words,
            "required_asset_count": constraints.required_asset_count,
            "additional_image_count": constraints.additional_image_count,
        },
        "article_brief": article_brief,
        "evidence_selection": evidence_selection,
        "pair": {
            "sender_id": opportunity_map.get("sender_id"),
            "receiver_id": opportunity_map.get("receiver_id"),
            "sender_source_pdf": opportunity_map.get("sender_source_pdf"),
            "receiver_source_pdf": opportunity_map.get("receiver_source_pdf"),
        },
        "topic": {
            "topic_id": selected_topic.get("topic_id"),
            "rank": selected_topic.get("rank"),
            "title": selected_topic.get("title"),
            "receiver_problem": selected_topic.get("receiver_problem"),
            "sender_capability": selected_topic.get("sender_capability"),
            "business_impact": selected_topic.get("business_impact"),
            "why_now": selected_topic.get("why_now"),
            "article_angle": selected_topic.get("article_angle"),
            "human_prompt": selected_topic.get("human_prompt"),
            "confidence": selected_topic.get("confidence"),
            "sender_evidence_ids": sender_ids,
            "receiver_evidence_ids": receiver_ids,
            "recommended_sender_assets": selected_topic.get("recommended_sender_assets", []),
            "recommended_receiver_assets": selected_topic.get("recommended_receiver_assets", []),
        },
        "sender_evidence": evidence_payload(sender_evidence_by_id, sender_ids),
        "receiver_evidence": evidence_payload(receiver_evidence_by_id, receiver_ids),
        "assets": article_asset_payload(
            topic=topic,
            sender_asset_by_id=sender_asset_by_id,
            receiver_asset_by_id=receiver_asset_by_id,
        ),
    }


def evidence_lookup(profile: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("evidence_id")): item
        for item in profile.get("evidence", [])
        if isinstance(item, dict) and item.get("evidence_id")
    }


def asset_lookup(profile: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("asset_id")): item
        for item in profile.get("visual_assets", [])
        if isinstance(item, dict) and item.get("asset_id")
    }


def evidence_payload(evidence_by_id: dict[str, dict[str, Any]], evidence_ids: tuple[str, ...]) -> list[dict[str, Any]]:
    payload = []
    for evidence_id in evidence_ids:
        evidence = evidence_by_id.get(evidence_id)
        if not evidence:
            continue
        source = evidence.get("source") if isinstance(evidence.get("source"), dict) else {}
        payload.append(
            {
                "evidence_id": evidence_id,
                "summary": evidence.get("summary") or truncate_text(str(evidence.get("text") or ""), max_length=280),
                "evidence_type": evidence.get("evidence_type"),
                "metrics": evidence.get("metrics", []),
                "entities": evidence.get("entities", []),
                "signal_tags": evidence.get("signal_tags", []),
                "text": truncate_text(str(evidence.get("text") or ""), max_length=PROMPT_EVIDENCE_MAX_CHARS),
                "source_pdf": source.get("source_pdf"),
                "page": source.get("page_number"),
                "categories": evidence.get("categories", []),
            }
        )
    return payload


def rerank_article_evidence_with_unsloth(
    prompt_payload: dict[str, Any],
    *,
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
    base_url: str,
    model: str,
    api_key_env: str,
    timeout: float,
) -> dict[str, Any]:
    api_key = os.environ.get(api_key_env)
    if not api_key:
        return prompt_payload_with_evidence_rerank_warning(
            prompt_payload,
            f"Skipped Unsloth evidence rerank because {api_key_env} is not set.",
        )

    request = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Return only JSON that selects article evidence from the provided candidate IDs.",
            },
            {
                "role": "user",
                "content": build_evidence_rerank_prompt(
                    prompt_payload,
                    sender_profile=sender_profile,
                    receiver_profile=receiver_profile,
                ),
            },
        ],
        "stream": False,
        "temperature": 0.0,
        "max_tokens": ARTICLE_RERANK_MAX_COMPLETION_TOKENS,
        "max_completion_tokens": ARTICLE_RERANK_MAX_COMPLETION_TOKENS,
        "enable_thinking": False,
        "reasoning_effort": "none",
    }
    try:
        response = httpx.post(
            f"{base_url.rstrip('/')}/chat/completions",
            json=request,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        response.raise_for_status()
    except httpx.HTTPError as exc:
        return prompt_payload_with_evidence_rerank_warning(
            prompt_payload,
            f"Unsloth evidence rerank failed; kept deterministic evidence selection: {exc}",
        )

    parsed = parse_openai_compatible_response(response.json())
    if parsed is None:
        return prompt_payload_with_evidence_rerank_warning(
            prompt_payload,
            "Unsloth evidence rerank returned malformed JSON; kept deterministic evidence selection.",
        )
    return apply_llm_evidence_rerank_response(
        prompt_payload,
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        rerank_response=parsed,
    )


def build_evidence_rerank_prompt(
    prompt_payload: dict[str, Any],
    *,
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
) -> str:
    rerank_payload = {
        "article_brief": prompt_payload.get("article_brief", {}),
        "topic": prompt_payload.get("topic", {}),
        "rules": {
            "select_at_most_per_role": ARTICLE_EVIDENCE_MAX_PER_ROLE,
            "select_only_candidate_ids": True,
            "prefer": [
                "direct support for the article brief",
                "specific capabilities, pain points, metrics, named entities, or operational context",
                "evidence that connects sender capability to receiver problem",
            ],
            "reject": [
                "boilerplate",
                "generic company description",
                "evidence unrelated to the requested article angle",
            ],
        },
        "deterministic_selection": {
            "strategy": (prompt_payload.get("evidence_selection") or {}).get("strategy")
            if isinstance(prompt_payload.get("evidence_selection"), dict)
            else None,
            "sender": (prompt_payload.get("evidence_selection") or {}).get("sender", [])
            if isinstance(prompt_payload.get("evidence_selection"), dict)
            else [],
            "receiver": (prompt_payload.get("evidence_selection") or {}).get("receiver", [])
            if isinstance(prompt_payload.get("evidence_selection"), dict)
            else [],
        },
        "sender_candidates": evidence_rerank_candidates(
            sender_profile,
            candidate_records=evidence_selection_candidates(prompt_payload, role="sender"),
        ),
        "receiver_candidates": evidence_rerank_candidates(
            receiver_profile,
            candidate_records=evidence_selection_candidates(prompt_payload, role="receiver"),
        ),
    }
    return (
        "Judge which evidence should be used for the final B2B article.\n"
        "Return valid JSON only, with this shape:\n"
        "{"
        "\"selected_sender_evidence\": [{\"evidence_id\": \"...\", \"relevance_score\": 0-10, "
        "\"usage\": \"primary_capability|supporting_detail|metric|context\", \"reason\": \"...\"}], "
        "\"selected_receiver_evidence\": [{\"evidence_id\": \"...\", \"relevance_score\": 0-10, "
        "\"usage\": \"primary_problem|supporting_detail|metric|context\", \"reason\": \"...\"}], "
        "\"coverage_warnings\": [\"missing metric evidence\", \"...\"]"
        "}.\n"
        "Do not invent evidence IDs. If the candidate pool is weak, select the best valid candidates and explain the gap in coverage_warnings.\n\n"
        f"Evidence rerank payload:\n{json.dumps(rerank_payload, ensure_ascii=False, indent=2)}"
    )


def evidence_selection_candidates(prompt_payload: dict[str, Any], *, role: ArticleAssetRole | str) -> list[dict[str, Any]]:
    selection = prompt_payload.get("evidence_selection") if isinstance(prompt_payload.get("evidence_selection"), dict) else {}
    key = f"{role}_candidates"
    candidates = selection.get(key)
    if isinstance(candidates, list):
        return [item for item in candidates if isinstance(item, dict)]
    fallback = selection.get(str(role))
    if isinstance(fallback, list):
        return [item for item in fallback if isinstance(item, dict)]
    return []


def evidence_rerank_candidates(
    profile: dict[str, Any],
    *,
    candidate_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    lookup = evidence_lookup(profile)
    evidence_ids = tuple(
        str(record.get("evidence_id") or "")
        for record in candidate_records
        if isinstance(record, dict) and record.get("evidence_id")
    )
    evidence_by_id = {item["evidence_id"]: item for item in evidence_payload(lookup, evidence_ids)}
    candidates: list[dict[str, Any]] = []
    for record in candidate_records:
        evidence_id = str(record.get("evidence_id") or "")
        evidence = evidence_by_id.get(evidence_id)
        if not evidence:
            continue
        candidates.append(
            {
                **evidence,
                "deterministic_score": record.get("score"),
                "deterministic_reason": record.get("reason"),
                "pinned_from_topic": bool(record.get("pinned_from_topic")),
            }
        )
    return candidates


def apply_llm_evidence_rerank_response(
    prompt_payload: dict[str, Any],
    *,
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
    rerank_response: dict[str, Any],
) -> dict[str, Any]:
    selection = prompt_payload.get("evidence_selection") if isinstance(prompt_payload.get("evidence_selection"), dict) else {}
    max_count = int_value(selection.get("max_count_per_role"), ARTICLE_EVIDENCE_MAX_PER_ROLE)
    sender_records, sender_warnings = validated_llm_evidence_selection(
        llm_rerank_items(rerank_response, role="sender"),
        role="sender",
        candidate_records=evidence_selection_candidates(prompt_payload, role="sender"),
        fallback_records=selection.get("sender", []) if isinstance(selection.get("sender"), list) else [],
        max_count=max_count,
    )
    receiver_records, receiver_warnings = validated_llm_evidence_selection(
        llm_rerank_items(rerank_response, role="receiver"),
        role="receiver",
        candidate_records=evidence_selection_candidates(prompt_payload, role="receiver"),
        fallback_records=selection.get("receiver", []) if isinstance(selection.get("receiver"), list) else [],
        max_count=max_count,
    )
    warnings = [*sender_warnings, *receiver_warnings]
    coverage_warnings = clean_string_list(
        rerank_response.get("coverage_warnings") or rerank_response.get("coverage_gaps") or []
    )

    sender_ids = tuple(record["evidence_id"] for record in sender_records)
    receiver_ids = tuple(record["evidence_id"] for record in receiver_records)
    updated = dict(prompt_payload)
    updated_topic = dict(prompt_payload.get("topic") if isinstance(prompt_payload.get("topic"), dict) else {})
    updated_topic["sender_evidence_ids"] = sender_ids
    updated_topic["receiver_evidence_ids"] = receiver_ids
    updated["topic"] = updated_topic
    updated["sender_evidence"] = evidence_payload(evidence_lookup(sender_profile), sender_ids)
    updated["receiver_evidence"] = evidence_payload(evidence_lookup(receiver_profile), receiver_ids)

    updated_selection = dict(selection)
    updated_selection["deterministic_strategy"] = selection.get("strategy")
    updated_selection["strategy"] = "unsloth_evidence_rerank_v1"
    updated_selection["sender"] = sender_records
    updated_selection["receiver"] = receiver_records
    updated_selection["coverage_warnings"] = coverage_warnings
    updated_selection["rerank_warnings"] = warnings
    updated["evidence_selection"] = updated_selection
    updated["coverage_warnings"] = coverage_warnings
    updated["evidence_rerank_warnings"] = warnings
    return updated


def llm_rerank_items(rerank_response: dict[str, Any], *, role: ArticleAssetRole | str) -> list[Any]:
    for key in (
        f"selected_{role}_evidence",
        f"{role}_evidence",
        f"{role}_evidence_ids",
        str(role),
    ):
        value = rerank_response.get(key)
        if isinstance(value, list):
            return value
        if isinstance(value, dict):
            for nested_key in ("selected", "evidence", "evidence_ids"):
                nested = value.get(nested_key)
                if isinstance(nested, list):
                    return nested
    return []


def validated_llm_evidence_selection(
    raw_items: list[Any],
    *,
    role: ArticleAssetRole | str,
    candidate_records: list[dict[str, Any]],
    fallback_records: list[dict[str, Any]],
    max_count: int,
) -> tuple[list[dict[str, Any]], list[str]]:
    candidate_by_id = {
        str(record.get("evidence_id")): record
        for record in candidate_records
        if isinstance(record, dict) and record.get("evidence_id")
    }
    warnings: list[str] = []
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw_item in raw_items:
        evidence_id = llm_selected_evidence_id(raw_item)
        if not evidence_id:
            continue
        if evidence_id in seen:
            continue
        if evidence_id not in candidate_by_id:
            warnings.append(f"Ignored unknown {role} evidence id from Unsloth rerank: {evidence_id}")
            continue
        selected.append(llm_selected_record(raw_item, deterministic_record=candidate_by_id[evidence_id]))
        seen.add(evidence_id)
        if len(selected) >= max(max_count, 1):
            break

    if selected:
        return selected, warnings

    fallback = [
        llm_selected_record({"evidence_id": record.get("evidence_id")}, deterministic_record=record)
        for record in fallback_records[: max(max_count, 1)]
        if isinstance(record, dict) and record.get("evidence_id")
    ]
    warnings.append(f"Unsloth evidence reranker returned no valid {role} evidence; kept deterministic fallback.")
    return fallback, warnings


def llm_selected_evidence_id(raw_item: Any) -> str:
    if isinstance(raw_item, str):
        return raw_item.strip()
    if isinstance(raw_item, dict):
        for key in ("evidence_id", "id"):
            value = raw_item.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def llm_selected_record(raw_item: Any, *, deterministic_record: dict[str, Any]) -> dict[str, Any]:
    raw = raw_item if isinstance(raw_item, dict) else {}
    deterministic_score = float_value(deterministic_record.get("score"))
    score = float_value(raw.get("relevance_score", raw.get("score", deterministic_score)), deterministic_score)
    reason = clean_text(str(raw.get("reason") or raw.get("rationale") or ""))
    usage = clean_text(str(raw.get("usage") or "supporting_detail"))
    return {
        "evidence_id": str(deterministic_record.get("evidence_id") or raw.get("evidence_id") or ""),
        "relevance_score": round(score, 3),
        "usage": usage or "supporting_detail",
        "reason": reason or "Selected by Unsloth evidence reranker.",
        "deterministic_score": deterministic_record.get("score"),
        "deterministic_reason": deterministic_record.get("reason"),
        "pinned_from_topic": bool(deterministic_record.get("pinned_from_topic")),
    }


def prompt_payload_with_evidence_rerank_warning(prompt_payload: dict[str, Any], warning: str) -> dict[str, Any]:
    updated = dict(prompt_payload)
    warnings = [str(item) for item in updated.get("evidence_rerank_warnings", []) if isinstance(item, str)]
    warnings.append(warning)
    updated["evidence_rerank_warnings"] = warnings
    selection = dict(updated.get("evidence_selection") if isinstance(updated.get("evidence_selection"), dict) else {})
    selection["llm_rerank_status"] = "skipped_or_failed"
    selection["rerank_warnings"] = warnings
    updated["evidence_selection"] = selection
    return updated


def clean_string_list(value: Any, *, max_count: int = 8) -> list[str]:
    if isinstance(value, str):
        items = [value]
    elif isinstance(value, list):
        items = value
    else:
        items = []
    cleaned = [clean_text(str(item)) for item in items if clean_text(str(item))]
    return cleaned[:max_count]


def article_asset_payload(
    *,
    topic: dict[str, Any],
    sender_asset_by_id: dict[str, dict[str, Any]],
    receiver_asset_by_id: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    assets: list[dict[str, Any]] = []
    for role, field, lookup in (
        ("sender", "recommended_sender_assets", sender_asset_by_id),
        ("receiver", "recommended_receiver_assets", receiver_asset_by_id),
    ):
        for recommendation in topic.get(field, []):
            if not isinstance(recommendation, dict):
                continue
            asset_id = str(recommendation.get("asset_id") or "")
            asset = lookup.get(asset_id)
            if not asset:
                continue
            record = curated_asset_record(asset, role=role)
            assets.append(
                {
                    "asset_id": asset_id,
                    "role": role,
                    "usage": recommendation.get("usage") or asset.get("selected_for") or "supporting_visual",
                    "reason": recommendation.get("reason") or "Recommended from the opportunity map.",
                    "asset_type": record.get("asset_type"),
                    "caption": record.get("caption"),
                    "description": record.get("description"),
                    "description_source": record.get("description_source"),
                    "path": record.get("path"),
                    "source_pdf": record.get("source_pdf"),
                    "page": record.get("page_number"),
                }
            )
    return assets[:PROMPT_ASSET_MAX_COUNT]


def build_article_prompt(prompt_payload: dict[str, Any]) -> str:
    constraints = prompt_payload["layout_constraints"]
    human_prompt = clean_text(str(prompt_payload.get("topic", {}).get("human_prompt") or ""))
    human_prompt_block = (
        f"Human article brief:\n{human_prompt}\n\n"
        if human_prompt
        else ""
    )
    return (
        "You are generating a short, layout-ready B2B marketing article as JSON.\n"
        "Use only the provided opportunity topic, curated evidence, and assets. Do not invent facts, metrics, names, "
        "customer claims, or capabilities.\n"
        "The article must connect the receiver's cited problem or priority to the sender's cited capability.\n"
        "If a human article brief is present, treat it as the primary editorial direction while still obeying the evidence limits.\n"
        "Every factual claim must be supported by at least one provided sender or receiver evidence_id.\n"
        "The evidence has already been query-ranked for this article brief; use evidence_selection reasons to understand why each item was included.\n"
        "Use evidence summary, evidence_type, metrics, entities, and signal_tags to judge relevance before using the full text.\n"
        "If coverage_warnings are present, respect those gaps and add article warnings instead of filling them with invented claims.\n"
        "Write concrete business language, not generic hype. Do not include markdown.\n\n"
        "Use the provided asset caption, description, and description_source when selecting assets or referring to visuals. "
        "Treat description_source as provenance; do not pretend pixel-level inspection when the description is only source-context based.\n\n"
        f"{human_prompt_block}"
        "Return one JSON object with this top-level shape:\n"
        "{\"article\": {\"headline\": \"...\", \"subheadline\": \"...\", \"body_blocks\": [\"...\", \"...\", \"...\"], "
        "\"selling_points\": [\"...\", \"...\", \"...\"], \"pull_quote\": \"...\", \"cta\": \"...\"}, \"assets\": [...], "
        "\"source_evidence_ids\": {\"sender\": [...], \"receiver\": [...]}, \"warnings\": []}\n\n"
        "Constraints:\n"
        f"- headline: max {constraints['headline_max_words']} words\n"
        f"- subheadline: max {constraints['subheadline_max_words']} words\n"
        f"- body_blocks: exactly {constraints['body_block_count']} blocks, total max {constraints['body_max_words']} words\n"
        f"- selling_points: exactly {constraints['selling_point_count']} bullets, each max {constraints['selling_point_max_words']} words\n"
        "- selling_points: explain why the receiver should choose the sender, the advantage gained, and what improves after adoption\n"
        f"- pull_quote: max {constraints['pull_quote_max_words']} words\n"
        f"- cta: max {constraints['cta_max_words']} words\n"
        f"- assets: select at least {constraints['required_asset_count']} assets when available, including sender and receiver logos\n"
        f"- additional images beyond logos: target {constraints['additional_image_count']} supporting visual(s)\n"
        "- assets: choose only from provided asset_id values; include role, usage, reason\n"
        "- source_evidence_ids.sender: cite only provided sender evidence ids\n"
        "- source_evidence_ids.receiver: cite only provided receiver evidence ids\n\n"
        f"Article generation payload:\n{json.dumps(prompt_payload, ensure_ascii=False, indent=2)}"
    )


def call_unsloth_article(
    prompt: str,
    *,
    constraints: ArticleLayoutConstraints,
    base_url: str,
    model: str,
    api_key_env: str,
    timeout: float,
    temperature: float,
    max_completion_tokens: int,
) -> dict[str, Any]:
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise B2BArticleGenerationError(f"Missing {api_key_env}. Set it before using --provider unsloth.")
    headers = {"Authorization": f"Bearer {api_key}"}
    request = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Return only structured article JSON grounded in provided evidence.",
            },
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "temperature": temperature,
        "max_tokens": max_completion_tokens,
        "max_completion_tokens": max_completion_tokens,
        "enable_thinking": False,
        "reasoning_effort": "none",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "submit_b2b_article",
                    "description": "Submit the layout-ready B2B article JSON.",
                    "parameters": article_json_schema(constraints=constraints),
                },
            }
        ],
        "tool_choice": {"type": "function", "function": {"name": "submit_b2b_article"}},
    }
    url = f"{base_url.rstrip('/')}/chat/completions"
    try:
        response = httpx.post(url, json=request, headers=headers, timeout=timeout)
        if response.status_code == 422:
            return call_unsloth_article_json_fallback(
                prompt,
                base_url=base_url,
                model=model,
                headers=headers,
                timeout=timeout,
                temperature=temperature,
                max_completion_tokens=max_completion_tokens,
            )
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise B2BArticleGenerationError(
            f"Unsloth article request timed out after {timeout:.0f}s. Reduce selected topics or increase --timeout."
        ) from exc
    except httpx.HTTPError as exc:
        raise B2BArticleGenerationError(f"Failed to call Unsloth at {base_url}: {exc}") from exc

    payload = response.json()
    parsed = parse_openai_compatible_response(payload)
    if parsed is None:
        return call_unsloth_article_json_fallback(
            prompt,
            base_url=base_url,
            model=model,
            headers=headers,
            timeout=timeout,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
        )
    return parsed


def call_unsloth_article_json_fallback(
    prompt: str,
    *,
    base_url: str,
    model: str,
    headers: dict[str, str],
    timeout: float,
    temperature: float,
    max_completion_tokens: int,
) -> dict[str, Any]:
    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Return valid JSON only. No markdown."},
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "temperature": temperature,
        "max_tokens": max_completion_tokens,
        "max_completion_tokens": max_completion_tokens,
        "enable_thinking": False,
        "reasoning_effort": "none",
    }
    try:
        response = httpx.post(f"{base_url.rstrip('/')}/chat/completions", json=request, headers=headers, timeout=timeout)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise B2BArticleGenerationError(f"Failed to call Unsloth JSON fallback at {base_url}: {exc}") from exc
    payload = response.json()
    parsed = parse_openai_compatible_response(payload)
    if parsed is None:
        reason = response_finish_reason(payload)
        if reason == "length":
            raise B2BArticleGenerationError(
                "Unsloth returned truncated article JSON. Rerun with larger --max-completion-tokens "
                "or generate fewer topics."
            )
        raise B2BArticleGenerationError("Unsloth returned malformed article JSON.")
    return parsed


def build_mock_article(prompt_payload: dict[str, Any]) -> dict[str, Any]:
    topic = prompt_payload["topic"]
    sender_evidence = prompt_payload.get("sender_evidence", [])
    receiver_evidence = prompt_payload.get("receiver_evidence", [])
    sender_text = first_text(sender_evidence, str(topic.get("sender_capability") or "the sender capability"))
    receiver_text = first_text(receiver_evidence, str(topic.get("receiver_problem") or "the receiver priority"))
    assets = [
        {
            "asset_id": asset.get("asset_id"),
            "role": asset.get("role"),
            "usage": asset.get("usage"),
            "reason": asset.get("reason"),
        }
        for asset in prompt_payload.get("assets", [])
        if asset.get("asset_id") and asset.get("role")
    ]
    return {
        "article": {
            "headline": topic.get("title") or "Targeted B2B Opportunity",
            "subheadline": (
                f"{prompt_payload['pair']['sender_id']} can connect cited AI capability to "
                f"{prompt_payload['pair']['receiver_id']}'s documented priority."
            ),
            "body_blocks": [
                (
                    f"{prompt_payload['pair']['receiver_id']} has a clear operating context: "
                    f"{truncate_text(receiver_text, max_length=360)}"
                ),
                (
                    f"{prompt_payload['pair']['sender_id']} brings a matching capability: "
                    f"{truncate_text(sender_text, max_length=360)}"
                ),
                (
                    f"The article angle is {topic.get('article_angle')}. The business impact is "
                    f"{topic.get('business_impact')}"
                ),
            ],
            "selling_points": fallback_selling_points(prompt_payload),
            "pull_quote": topic.get("business_impact") or "Grounded evidence links the need to the capability.",
            "cta": "Explore the opportunity",
        },
        "assets": assets,
        "source_evidence_ids": {
            "sender": list(topic.get("sender_evidence_ids", [])),
            "receiver": list(topic.get("receiver_evidence_ids", [])),
        },
        "warnings": ["Mock provider output. Use provider=unsloth for LLM article copy."],
    }


def first_text(evidence: list[dict[str, Any]], fallback: str) -> str:
    for item in evidence:
        text = str(item.get("text") or "").strip()
        if text:
            return text
    return fallback


def normalize_generated_article(
    raw_output: dict[str, Any],
    *,
    opportunity_map: dict[str, Any],
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
    topic: dict[str, Any],
    prompt_payload: dict[str, Any],
    constraints: ArticleLayoutConstraints,
    provider: str,
    model: str,
) -> GeneratedArticle:
    topic = prompt_payload.get("topic") if isinstance(prompt_payload.get("topic"), dict) else topic
    raw_article = raw_output.get("article") if isinstance(raw_output.get("article"), dict) else {}
    warnings = [str(item) for item in raw_output.get("warnings", []) if isinstance(item, str)]
    warnings.extend(
        str(item)
        for item in prompt_payload.get("evidence_rerank_warnings", [])
        if isinstance(item, str)
    )
    warnings.extend(
        f"Evidence coverage warning: {item}"
        for item in prompt_payload.get("coverage_warnings", [])
        if isinstance(item, str)
    )

    body_blocks = raw_article.get("body_blocks") if isinstance(raw_article, dict) else []
    if not isinstance(body_blocks, list):
        body_blocks = []
        warnings.append("article.body_blocks was missing or not a list.")
    normalized_blocks = [clean_text(str(block)) for block in body_blocks if clean_text(str(block))]
    fallback_blocks = fallback_body_blocks(prompt_payload)
    while len(normalized_blocks) < constraints.body_block_count:
        normalized_blocks.append(fallback_blocks[len(normalized_blocks) % len(fallback_blocks)])
        warnings.append("Filled missing article body block from grounded fallback text.")
    if len(normalized_blocks) > constraints.body_block_count:
        normalized_blocks = normalized_blocks[: constraints.body_block_count]
        warnings.append("Trimmed extra article body blocks.")

    block_budget = max(1, constraints.body_max_words // constraints.body_block_count)
    normalized_blocks = [
        fit_words(
            block,
            max_words=block_budget,
            field_name=f"body_blocks[{index}]",
            warnings=warnings,
        )
        for index, block in enumerate(normalized_blocks)
    ]

    selling_points = raw_article.get("selling_points") if isinstance(raw_article, dict) else []
    if not isinstance(selling_points, list):
        selling_points = []
        warnings.append("article.selling_points was missing or not a list.")
    normalized_selling_points = [clean_text(str(point)) for point in selling_points if clean_text(str(point))]
    fallback_points = fallback_selling_points(prompt_payload)
    while len(normalized_selling_points) < constraints.selling_point_count:
        normalized_selling_points.append(fallback_points[len(normalized_selling_points) % len(fallback_points)])
        warnings.append("Filled missing selling point from grounded fallback text.")
    if len(normalized_selling_points) > constraints.selling_point_count:
        normalized_selling_points = normalized_selling_points[: constraints.selling_point_count]
        warnings.append("Trimmed extra selling points.")
    normalized_selling_points = [
        fit_words(
            point,
            max_words=constraints.selling_point_max_words,
            field_name=f"selling_points[{index}]",
            warnings=warnings,
        )
        for index, point in enumerate(normalized_selling_points)
    ]

    article = ArticleBody(
        headline=fit_words(
            str(raw_article.get("headline") or topic.get("title") or "B2B Opportunity"),
            max_words=constraints.headline_max_words,
            field_name="headline",
            warnings=warnings,
        ),
        subheadline=fit_words(
            str(raw_article.get("subheadline") or topic.get("article_angle") or "Grounded opportunity for B2B outreach."),
            max_words=constraints.subheadline_max_words,
            field_name="subheadline",
            warnings=warnings,
        ),
        body_blocks=tuple(normalized_blocks),
        selling_points=tuple(normalized_selling_points),
        pull_quote=fit_words(
            str(raw_article.get("pull_quote") or topic.get("business_impact") or "Evidence defines the opportunity."),
            max_words=constraints.pull_quote_max_words,
            field_name="pull_quote",
            warnings=warnings,
        ),
        cta=fit_words(
            str(raw_article.get("cta") or "Explore the opportunity"),
            max_words=constraints.cta_max_words,
            field_name="cta",
            warnings=warnings,
        ),
    )

    source_ids = normalize_source_evidence_ids(
        raw_output.get("source_evidence_ids"),
        topic=topic,
        warnings=warnings,
    )
    sources = build_article_sources(
        source_ids=source_ids,
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
    )
    contact = extract_article_contact(sender_profile, sender_id=str(opportunity_map.get("sender_id") or sender_profile.get("company_id") or ""), warnings=warnings)
    assets = normalize_article_assets(
        raw_output.get("assets"),
        topic=topic,
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        constraints=constraints,
        warnings=warnings,
    )

    return GeneratedArticle(
        template_id=constraints.template_id,
        sender_id=str(opportunity_map.get("sender_id") or sender_profile.get("company_id") or ""),
        receiver_id=str(opportunity_map.get("receiver_id") or receiver_profile.get("company_id") or ""),
        topic_id=str(topic.get("topic_id") or ""),
        topic_rank=int_value(topic.get("rank"), 0),
        topic_title=clean_text(str(topic.get("title") or "")),
        generated_at=now_utc(),
        provider=provider,
        model=model,
        article=article,
        assets=assets,
        contact=contact,
        sources=sources,
        layout_constraints=constraints,
        human_prompt=clean_text(str(topic.get("human_prompt") or "")),
        warnings=tuple(dict.fromkeys(warnings)),
    )


def fallback_body_blocks(prompt_payload: dict[str, Any]) -> list[str]:
    topic = prompt_payload["topic"]
    sender_text = first_text(prompt_payload.get("sender_evidence", []), str(topic.get("sender_capability") or ""))
    receiver_text = first_text(prompt_payload.get("receiver_evidence", []), str(topic.get("receiver_problem") or ""))
    return [
        f"The receiver context is grounded in cited evidence: {receiver_text}",
        f"The sender capability is grounded in cited evidence: {sender_text}",
        f"The article should focus on {topic.get('article_angle') or topic.get('title')}.",
    ]


def fallback_selling_points(prompt_payload: dict[str, Any]) -> list[str]:
    topic = prompt_payload["topic"]
    sender_id = str(prompt_payload.get("pair", {}).get("sender_id") or "the sender")
    receiver_id = str(prompt_payload.get("pair", {}).get("receiver_id") or "the receiver")
    sender_label = sender_id.upper() if sender_id.islower() else sender_id
    receiver_label = receiver_id.upper() if receiver_id.islower() else receiver_id
    sender_capability = sentence_fragment(str(topic.get("sender_capability") or "cited sender capabilities"))
    receiver_problem = sentence_fragment(str(topic.get("receiver_problem") or "the receiver priority"))
    business_impact = sentence_fragment(str(topic.get("business_impact") or "measurable operational improvement"))
    return [
        f"{receiver_label} gets a practical answer to {receiver_problem}.",
        f"{sender_label} provides {sender_capability} without forcing a generic, unsupported claim.",
        f"Adoption can turn the cited need into {business_impact}.",
    ]


def normalize_source_evidence_ids(
    raw_source_ids: Any,
    *,
    topic: dict[str, Any],
    warnings: list[str],
) -> dict[str, tuple[str, ...]]:
    allowed_sender = tuple(str(item) for item in topic.get("sender_evidence_ids", []) if isinstance(item, str))
    allowed_receiver = tuple(str(item) for item in topic.get("receiver_evidence_ids", []) if isinstance(item, str))
    raw = raw_source_ids if isinstance(raw_source_ids, dict) else {}
    sender_ids, removed_sender = filter_to_allowed_ids(raw.get("sender"), set(allowed_sender))
    receiver_ids, removed_receiver = filter_to_allowed_ids(raw.get("receiver"), set(allowed_receiver))
    if removed_sender:
        warnings.append(f"Removed invalid sender source evidence ids: {', '.join(removed_sender)}")
    if removed_receiver:
        warnings.append(f"Removed invalid receiver source evidence ids: {', '.join(removed_receiver)}")
    if not sender_ids:
        sender_ids = allowed_sender
        warnings.append("Filled sender source evidence ids from selected opportunity topic.")
    if not receiver_ids:
        receiver_ids = allowed_receiver
        warnings.append("Filled receiver source evidence ids from selected opportunity topic.")
    return {"sender": sender_ids, "receiver": receiver_ids}


def build_article_sources(
    *,
    source_ids: dict[str, tuple[str, ...]],
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
) -> tuple[ArticleSource, ...]:
    sources: list[ArticleSource] = []
    for role, profile in (("sender", sender_profile), ("receiver", receiver_profile)):
        evidence_by_id = evidence_lookup(profile)
        for evidence_id in source_ids[role]:
            evidence = evidence_by_id.get(evidence_id)
            if not evidence:
                continue
            source = evidence.get("source") if isinstance(evidence.get("source"), dict) else {}
            sources.append(
                ArticleSource(
                    role=role,  # type: ignore[arg-type]
                    company_id=str(profile.get("company_id") or ""),
                    evidence_id=evidence_id,
                    source_pdf=str(source.get("source_pdf") or profile.get("source_pdf") or ""),
                    page_number=int_or_none(source.get("page_number")),
                    snippet=truncate_text(str(evidence.get("text") or ""), max_length=280),
                )
            )
    return tuple(sources)


def normalize_article_assets(
    raw_assets: Any,
    *,
    topic: dict[str, Any],
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
    constraints: ArticleLayoutConstraints,
    warnings: list[str],
) -> tuple[ArticleAsset, ...]:
    sender_assets = asset_lookup(sender_profile)
    receiver_assets = asset_lookup(receiver_profile)
    raw_list = raw_assets if isinstance(raw_assets, list) else []
    if not raw_list:
        raw_list = [
            {**asset, "role": "sender"}
            for asset in topic.get("recommended_sender_assets", [])
            if isinstance(asset, dict)
        ] + [
            {**asset, "role": "receiver"}
            for asset in topic.get("recommended_receiver_assets", [])
            if isinstance(asset, dict)
        ]
        warnings.append("Filled article assets from selected opportunity topic recommendations.")

    normalized: list[ArticleAsset] = []
    seen: set[tuple[str, str]] = set()
    for raw_asset in raw_list:
        if not isinstance(raw_asset, dict):
            continue
        asset = article_asset_from_dict(raw_asset)
        lookup = sender_assets if asset.role == "sender" else receiver_assets
        curated_asset = lookup.get(asset.asset_id)
        if not curated_asset:
            warnings.append(f"Removed invalid {asset.role} asset id: {asset.asset_id}")
            continue
        key = (asset.role, asset.asset_id)
        if key in seen:
            continue
        seen.add(key)
        record = curated_asset_record(curated_asset, role=asset.role)
        normalized.append(
            ArticleAsset(
                asset_id=asset.asset_id,
                role=asset.role,
                usage=asset.usage or str(curated_asset.get("selected_for") or "supporting_visual"),
                reason=asset.reason or "Selected from curated visual assets.",
                path=str(record.get("path") or ""),
                caption=str(asset.caption or record.get("caption") or ""),
                description=str(asset.description or record.get("description") or ""),
                asset_type=str(record.get("asset_type") or asset.asset_type or ""),
                source_pdf=str(record.get("source_pdf") or asset.source_pdf or ""),
                page_number=int_or_none(record.get("page_number") or asset.page_number),
            )
        )
    return enforce_required_article_assets(
        tuple(normalized),
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        additional_image_count=constraints.additional_image_count,
        required_asset_count=constraints.required_asset_count,
        warnings=warnings,
    )


def extract_article_contact(sender_profile: dict[str, Any], *, sender_id: str, warnings: list[str]) -> ArticleContact:
    text = " ".join(
        str(item.get("text") or "")
        for item in sender_profile.get("evidence", [])
        if isinstance(item, dict)
    )
    email_match = re.search(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", text, flags=re.IGNORECASE)
    phone_match = re.search(r"(?:\+\d{1,3}[-.\s])?(?:\(?\d{2,4}\)?[-.\s]){2,}\d{2,4}", text)
    if email_match and phone_match and len(re.sub(r"\D", "", phone_match.group(0))) >= 7:
        return ArticleContact(
            email=email_match.group(0),
            phone=phone_match.group(0).strip(),
            source="extracted",
        )
    safe_sender_id = slugify(sender_id, max_length=48)
    warnings.append("Used placeholder article contact information because sender email or phone was not found in curated evidence.")
    return ArticleContact(
        email=f"contact@{safe_sender_id}.example.com",
        phone="+1-000-000-0000",
        source="placeholder",
    )


def filter_to_allowed_ids(raw_ids: Any, allowed_ids: set[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    ids = tuple(str(item) for item in raw_ids if isinstance(item, str)) if isinstance(raw_ids, list | tuple) else ()
    kept = tuple(item for item in ids if item in allowed_ids)
    removed = tuple(item for item in ids if item and item not in allowed_ids)
    return kept, removed


def fit_words(value: str, *, max_words: int, field_name: str, warnings: list[str]) -> str:
    cleaned = clean_text(value)
    words = cleaned.split()
    if len(words) <= max_words:
        return cleaned
    warnings.append(f"Trimmed {field_name} to {max_words} words.")
    return " ".join(words[:max_words]).rstrip(".,;:") + "..."


def truncate_text(value: str, *, max_length: int) -> str:
    cleaned = clean_text(value)
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[:max_length].rsplit(" ", 1)[0] + "..."


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def sentence_fragment(value: str) -> str:
    return clean_text(value).rstrip(" .;:")


def int_value(value: Any, fallback: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return fallback


def float_value(value: Any, fallback: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def slugify(value: str, *, max_length: int = 80) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    slug = re.sub(r"-+", "-", slug)
    return slug[:max_length].strip("-") or "item"


def generated_article_to_markdown(article: GeneratedArticle, *, markdown_path: Path | None = None) -> str:
    logo_assets = [asset for asset in article.assets if "logo" in asset.usage.lower()]
    supporting_assets = [asset for asset in article.assets if asset not in logo_assets]
    hero_asset = supporting_assets[0] if supporting_assets else (article.assets[0] if article.assets else None)

    lines = [
        f"# {article.article.headline}",
        "",
        f"**{article.sender_id.upper()} for {article.receiver_id.upper()}**",
        "",
    ]
    if logo_assets:
        lines.append("| Sender | Receiver |")
        lines.append("| --- | --- |")
        sender_logo = next((asset for asset in logo_assets if asset.role == "sender"), None)
        receiver_logo = next((asset for asset in logo_assets if asset.role == "receiver"), None)
        lines.append(
            f"| {markdown_image(sender_logo, markdown_path=markdown_path)} | {markdown_image(receiver_logo, markdown_path=markdown_path)} |"
        )
        lines.append("")

    lines.extend(
        [
            f"## {article.article.subheadline}",
            "",
        ]
    )
    if hero_asset is not None:
        lines.append(markdown_image(hero_asset, markdown_path=markdown_path))
        if hero_asset.caption:
            lines.append(f"*{hero_asset.caption}*")
        lines.append("")

    lines.extend(
        [
            "## Article",
            "",
        ]
    )
    for block in article.article.body_blocks:
        lines.append(block)
        lines.append("")
    if article.article.selling_points:
        lines.extend(
            [
                f"## Why {article.receiver_id.upper()} Should Consider {article.sender_id.upper()}",
                "",
            ]
        )
        lines.extend(f"- {point}" for point in article.article.selling_points)
        lines.append("")
    lines.append(f"> {article.article.pull_quote}")
    lines.append("")
    lines.append(f"**CTA:** {article.article.cta}")
    lines.append("")
    lines.extend(
        [
            "## Contact",
            "",
            f"- Email: {article.contact.email}",
            f"- Phone: {article.contact.phone}",
            f"- Contact source: {article.contact.source}",
            "",
            "## Run Metadata",
            "",
            f"- Pair: {article.sender_id} -> {article.receiver_id}",
            f"- Topic: {article.topic_id}",
            f"- Provider: {article.provider}",
            f"- Model: {article.model}",
            f"- Template: {article.template_id}",
        "",
        ]
    )
    if article.human_prompt:
        lines.extend(
            [
                "## Human Prompt",
                "",
                article.human_prompt,
                "",
            ]
        )
    if article.warnings:
        lines.append("## Warnings")
        lines.extend(f"- {warning}" for warning in article.warnings)
        lines.append("")

    lines.append("## Assets")
    if not article.assets:
        lines.append("- No assets selected.")
    for asset in article.assets:
        image = markdown_image(asset, markdown_path=markdown_path)
        prefix = f"{image} " if image else ""
        page = f", page {asset.page_number}" if asset.page_number is not None else ""
        description = f" Description: {asset.description}" if asset.description else ""
        lines.append(f"- {prefix}{asset.role}:{asset.asset_id} ({asset.usage}, {asset.asset_type}{page}) - {asset.reason}{description}")
    lines.append("")

    lines.append("## Sources")
    for source in article.sources:
        page = f", page {source.page_number}" if source.page_number is not None else ""
        lines.append(f"- {source.role}:{source.evidence_id} ({source.source_pdf}{page}) - {source.snippet}")
    lines.append("")
    return "\n".join(lines)


def markdown_image(asset: ArticleAsset | None, *, markdown_path: Path | None) -> str:
    if asset is None or not asset.path:
        return ""
    path = relative_markdown_path(asset.path, markdown_path=markdown_path) if markdown_path is not None else asset.path.replace("\\", "/")
    alt = (asset.caption or asset.usage or asset.asset_id).replace("|", " ")
    return f"![{alt}]({path})"


def write_generated_article(article: GeneratedArticle, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{article.topic_rank:02d}_{slugify(article.topic_title or article.topic_id)}_article"
    json_path = output_dir / f"{stem}.json"
    markdown_path = output_dir / f"{stem}.md"
    json_path.write_text(json.dumps(article.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    markdown_path.write_text(generated_article_to_markdown(article, markdown_path=markdown_path), encoding="utf-8")
    return json_path, markdown_path


def write_article_index(articles: tuple[GeneratedArticle, ...], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    index_path = output_dir / "article_index.json"
    index_payload = {
        "schema_name": "b2b_article_index_v1",
        "sender_id": articles[0].sender_id if articles else "",
        "receiver_id": articles[0].receiver_id if articles else "",
        "article_count": len(articles),
        "articles": [
            {
                "topic_id": article.topic_id,
                "topic_rank": article.topic_rank,
                "topic_title": article.topic_title,
                "headline": article.article.headline,
                "generation_mode": "human_prompt" if article.human_prompt else "opportunity_topic",
                "human_prompt": article.human_prompt,
                "provider": article.provider,
                "model": article.model,
                "source_count": len(article.sources),
                "asset_count": len(article.assets),
                "warning_count": len(article.warnings),
            }
            for article in articles
        ],
    }
    index_path.write_text(json.dumps(index_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return index_path


def write_article_prompt(prompt_payload: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    topic = prompt_payload["topic"]
    rank = int_value(topic.get("rank"), 0)
    stem = f"prompt_{rank:02d}_{slugify(str(topic.get('title') or topic.get('topic_id') or 'topic'))}.txt"
    prompt_path = output_dir / stem
    prompt_path.write_text(build_article_prompt(prompt_payload), encoding="utf-8")
    return prompt_path
