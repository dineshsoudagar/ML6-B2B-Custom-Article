from __future__ import annotations

import json
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import httpx

from app.schemas.b2b_opportunity import (
    EvidencePack,
    OpportunityScore,
    OpportunityTopic,
    PairAssetRecommendation,
    PairOpportunityReport,
    now_utc,
    opportunity_map_json_schema,
    pair_asset_recommendation_from_dict,
)

OpportunityProvider = Literal["mock", "unsloth"]

DEFAULT_UNSLOTH_BASE_URL = os.environ.get("UNSLOTH_BASE_URL", "http://localhost:8888/v1")
DEFAULT_UNSLOTH_MODEL = os.environ.get("UNSLOTH_MODEL", "unsloth/Qwen3.6-35B-A3B-MTP-GGUF")
DEFAULT_UNSLOTH_API_KEY_ENV = "UNSLOTH_API_KEY"
DEFAULT_MAX_COMPLETION_TOKENS = 8192
TARGET_TOPIC_COUNT = 10
ARTICLE_TOPIC_COUNT = 5
PROMPT_EVIDENCE_MAX_CHARS = 900

RECEIVER_CATEGORY_WEIGHTS = {
    "challenges": 10.0,
    "operations": 8.0,
    "strategy_initiatives": 8.0,
    "technologies": 7.5,
    "sustainability": 6.5,
    "financials": 6.0,
}
SENDER_CATEGORY_WEIGHTS = {
    "offerings": 10.0,
    "use_cases": 9.5,
    "value_propositions": 9.0,
    "technologies": 8.0,
    "proof_points": 7.0,
    "governance": 5.5,
}
PAIR_CATEGORY_MAP = {
    "challenges": ("offerings", "use_cases", "value_propositions", "technologies", "proof_points"),
    "operations": ("offerings", "use_cases", "value_propositions", "technologies"),
    "strategy_initiatives": ("offerings", "technologies", "value_propositions", "proof_points"),
    "technologies": ("technologies", "offerings", "governance", "use_cases"),
    "sustainability": ("governance", "technologies", "value_propositions", "proof_points"),
    "financials": ("value_propositions", "proof_points", "offerings", "use_cases"),
}
STOPWORDS = {
    "about",
    "across",
    "also",
    "based",
    "because",
    "business",
    "company",
    "could",
    "from",
    "group",
    "have",
    "into",
    "more",
    "such",
    "than",
    "that",
    "their",
    "there",
    "these",
    "this",
    "through",
    "with",
    "would",
}


class B2BOpportunityError(RuntimeError):
    pass


def match_b2b_opportunities_from_files(
    *,
    sender_curated_path: Path,
    receiver_curated_path: Path,
    provider: OpportunityProvider = "mock",
    base_url: str = DEFAULT_UNSLOTH_BASE_URL,
    model: str = DEFAULT_UNSLOTH_MODEL,
    api_key_env: str = DEFAULT_UNSLOTH_API_KEY_ENV,
    max_evidence_per_pack: int = 4,
    max_assets_per_role: int = 4,
    candidate_count: int = TARGET_TOPIC_COUNT,
    timeout: float = 600.0,
    temperature: float = 0.1,
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
) -> PairOpportunityReport:
    sender_profile = json.loads(sender_curated_path.read_text(encoding="utf-8"))
    receiver_profile = json.loads(receiver_curated_path.read_text(encoding="utf-8"))
    return match_b2b_opportunities(
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        provider=provider,
        base_url=base_url,
        model=model,
        api_key_env=api_key_env,
        max_evidence_per_pack=max_evidence_per_pack,
        max_assets_per_role=max_assets_per_role,
        candidate_count=candidate_count,
        timeout=timeout,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
    )


def match_b2b_opportunities(
    *,
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
    provider: OpportunityProvider = "mock",
    base_url: str = DEFAULT_UNSLOTH_BASE_URL,
    model: str = DEFAULT_UNSLOTH_MODEL,
    api_key_env: str = DEFAULT_UNSLOTH_API_KEY_ENV,
    max_evidence_per_pack: int = 4,
    max_assets_per_role: int = 4,
    candidate_count: int = TARGET_TOPIC_COUNT,
    timeout: float = 600.0,
    temperature: float = 0.1,
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
) -> PairOpportunityReport:
    validate_pair_profiles(sender_profile=sender_profile, receiver_profile=receiver_profile)
    evidence_packs = build_evidence_packs(
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        max_evidence_per_pack=max_evidence_per_pack,
        candidate_count=max(candidate_count, TARGET_TOPIC_COUNT),
    )
    prompt_payload = build_pair_prompt_payload(
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        evidence_packs=evidence_packs,
        max_assets_per_role=max_assets_per_role,
    )

    if provider == "mock":
        raw_output = build_mock_opportunity_map(prompt_payload)
    elif provider == "unsloth":
        prompt = build_pair_prompt(prompt_payload)
        raw_output = call_unsloth_opportunity_map(
            prompt,
            base_url=base_url,
            model=model,
            api_key_env=api_key_env,
            timeout=timeout,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
        )
    else:
        raise ValueError(f"Unsupported opportunity provider: {provider}")

    return normalize_pair_opportunity_report(
        raw_output,
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        evidence_packs=evidence_packs,
        provider=provider,
        model=model,
        prompt_payload=prompt_payload,
    )


def validate_pair_profiles(*, sender_profile: dict[str, Any], receiver_profile: dict[str, Any]) -> None:
    if sender_profile.get("role") != "sender":
        raise ValueError("Expected sender_curated profile with role='sender'.")
    if receiver_profile.get("role") != "receiver":
        raise ValueError("Expected receiver_curated profile with role='receiver'.")
    if not sender_profile.get("evidence"):
        raise ValueError("Sender curated profile has no evidence records.")
    if not receiver_profile.get("evidence"):
        raise ValueError("Receiver curated profile has no evidence records.")


def build_evidence_packs(
    *,
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
    max_evidence_per_pack: int,
    candidate_count: int,
) -> tuple[EvidencePack, ...]:
    sender_by_category = evidence_by_category(sender_profile)
    receiver_by_category = evidence_by_category(receiver_profile)
    packs: list[EvidencePack] = []
    pack_index = 1
    for receiver_category, sender_categories in PAIR_CATEGORY_MAP.items():
        receiver_evidence = receiver_by_category.get(receiver_category, ())[:max_evidence_per_pack]
        if not receiver_evidence:
            continue
        receiver_terms = terms_from_evidence(receiver_evidence)
        for sender_category in sender_categories:
            sender_evidence = sender_by_category.get(sender_category, ())[:max_evidence_per_pack]
            if not sender_evidence:
                continue
            sender_terms = terms_from_evidence(sender_evidence)
            score = score_pack(
                receiver_category=receiver_category,
                sender_category=sender_category,
                receiver_evidence=receiver_evidence,
                sender_evidence=sender_evidence,
                receiver_terms=receiver_terms,
                sender_terms=sender_terms,
                sender_profile=sender_profile,
                receiver_profile=receiver_profile,
            )
            packs.append(
                EvidencePack(
                    pack_id=f"pack_{pack_index:04d}",
                    title=pack_title(receiver_category=receiver_category, sender_category=sender_category),
                    receiver_categories=(receiver_category,),
                    sender_categories=(sender_category,),
                    receiver_evidence_ids=tuple(str(item["evidence_id"]) for item in receiver_evidence),
                    sender_evidence_ids=tuple(str(item["evidence_id"]) for item in sender_evidence),
                    receiver_terms=receiver_terms,
                    sender_terms=sender_terms,
                    score=score,
                )
            )
            pack_index += 1

    ranked = sorted(packs, key=lambda pack: pack.score, reverse=True)
    return tuple(replace(pack, pack_id=f"pack_{index:04d}") for index, pack in enumerate(ranked[:candidate_count], start=1))


def evidence_by_category(profile: dict[str, Any]) -> dict[str, tuple[dict[str, Any], ...]]:
    evidence_by_id = {
        str(item.get("evidence_id")): item
        for item in profile.get("evidence", [])
        if isinstance(item, dict) and item.get("evidence_id")
    }
    result: dict[str, tuple[dict[str, Any], ...]] = {}
    for section in profile.get("sections", []):
        if not isinstance(section, dict):
            continue
        category = str(section.get("category") or "")
        section_evidence = [
            evidence_by_id[str(evidence_id)]
            for evidence_id in section.get("evidence_ids", [])
            if str(evidence_id) in evidence_by_id
        ]
        result[category] = tuple(section_evidence)
    return result


def terms_from_evidence(evidence: tuple[dict[str, Any], ...], *, max_terms: int = 16) -> tuple[str, ...]:
    counts: dict[str, int] = {}
    for item in evidence:
        structured = " ".join(
            str(value or "")
            for value in (
                item.get("summary"),
                item.get("evidence_type"),
                " ".join(str(tag) for tag in item.get("signal_tags", []) if isinstance(tag, str)),
                " ".join(str(metric) for metric in item.get("metrics", []) if isinstance(metric, str)),
                " ".join(str(entity) for entity in item.get("entities", []) if isinstance(entity, str)),
                item.get("text"),
            )
        )
        for token in tokenize(structured):
            counts[token] = counts.get(token, 0) + 1
    ranked = sorted(counts.items(), key=lambda pair: (pair[1], pair[0]), reverse=True)
    return tuple(term for term, _count in ranked[:max_terms])


def tokenize(value: str) -> tuple[str, ...]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9-]{3,}", value.lower())
    return tuple(token for token in tokens if token not in STOPWORDS)


def score_pack(
    *,
    receiver_category: str,
    sender_category: str,
    receiver_evidence: tuple[dict[str, Any], ...],
    sender_evidence: tuple[dict[str, Any], ...],
    receiver_terms: tuple[str, ...],
    sender_terms: tuple[str, ...],
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
) -> float:
    overlap = len(set(receiver_terms).intersection(sender_terms))
    receiver_need = RECEIVER_CATEGORY_WEIGHTS.get(receiver_category, 3.0)
    sender_fit = SENDER_CATEGORY_WEIGHTS.get(sender_category, 3.0)
    evidence_strength = min(len(receiver_evidence), 4) + min(len(sender_evidence), 4)
    structured_strength = structured_evidence_strength(receiver_evidence) + structured_evidence_strength(sender_evidence)
    asset_support = min(len(sender_profile.get("visual_assets", [])), 2) + min(len(receiver_profile.get("visual_assets", [])), 2)
    return round(receiver_need + sender_fit + overlap * 1.75 + evidence_strength * 0.7 + structured_strength * 0.35 + asset_support * 0.35, 3)


def structured_evidence_strength(evidence: tuple[dict[str, Any], ...]) -> float:
    score = 0.0
    for item in evidence[:4]:
        if item.get("summary"):
            score += 0.5
        if item.get("metrics"):
            score += 0.75
        if item.get("signal_tags"):
            score += 0.5
    return min(score, 4.0)


def pack_title(*, receiver_category: str, sender_category: str) -> str:
    return f"{titleize(sender_category)} for {titleize(receiver_category)}"


def titleize(value: str) -> str:
    return value.replace("_", " ").title()


def build_pair_prompt_payload(
    *,
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
    evidence_packs: tuple[EvidencePack, ...],
    max_assets_per_role: int,
) -> dict[str, Any]:
    sender_evidence = evidence_lookup(sender_profile)
    receiver_evidence = evidence_lookup(receiver_profile)
    return {
        "sender": {
            "company_id": sender_profile.get("company_id"),
            "source_pdf": sender_profile.get("source_pdf"),
            "assets": asset_payload(sender_profile, max_assets=max_assets_per_role),
        },
        "receiver": {
            "company_id": receiver_profile.get("company_id"),
            "source_pdf": receiver_profile.get("source_pdf"),
            "assets": asset_payload(receiver_profile, max_assets=max_assets_per_role),
        },
        "evidence_packs": [
            {
                "pack_id": pack.pack_id,
                "title": pack.title,
                "score": pack.score,
                "receiver_categories": pack.receiver_categories,
                "sender_categories": pack.sender_categories,
                "receiver_terms": pack.receiver_terms,
                "sender_terms": pack.sender_terms,
                "receiver_evidence": evidence_payload(receiver_evidence, pack.receiver_evidence_ids),
                "sender_evidence": evidence_payload(sender_evidence, pack.sender_evidence_ids),
            }
            for pack in evidence_packs
        ],
    }


def evidence_lookup(profile: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(item.get("evidence_id")): item
        for item in profile.get("evidence", [])
        if isinstance(item, dict) and item.get("evidence_id")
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


def asset_payload(profile: dict[str, Any], *, max_assets: int) -> list[dict[str, Any]]:
    assets = []
    for asset in profile.get("visual_assets", [])[:max_assets]:
        if not isinstance(asset, dict):
            continue
        source = asset.get("source") if isinstance(asset.get("source"), dict) else {}
        assets.append(
            {
                "asset_id": asset.get("asset_id"),
                "asset_type": asset.get("asset_type"),
                "selected_for": asset.get("selected_for"),
                "caption": asset.get("caption"),
                "description": asset.get("description"),
                "path": asset.get("path"),
                "source_pdf": source.get("source_pdf"),
                "page": source.get("page_number"),
            }
        )
    return assets


def build_pair_prompt(prompt_payload: dict[str, Any]) -> str:
    return (
        "You are creating a pair-specific B2B opportunity map for marketing collateral.\n"
        "Use only the provided evidence packs. Do not invent facts, brands, capabilities, metrics, or customer needs.\n"
        "Each opportunity must connect a receiver problem or priority to a sender capability.\n"
        "Every opportunity must cite at least one sender_evidence_id and one receiver_evidence_id from the same evidence pack.\n"
        "Use evidence summary, evidence_type, metrics, entities, and signal_tags to judge fit before using full text.\n"
        "Return exactly 10 ranked opportunity topics. Ranks 1-5 must be selected_for_article=true; ranks 6-10 false.\n"
        "Keep language concrete and article-ready, but not final marketing copy.\n"
        "Return one JSON object only. Do not use markdown. Do not include commentary outside JSON.\n\n"
        "Required fields per opportunity:\n"
        "topic_id, evidence_pack_id, rank, selected_for_article, title, receiver_problem, sender_capability, "
        "business_impact, why_now, article_angle, sender_evidence_ids, receiver_evidence_ids, "
        "recommended_sender_assets, recommended_receiver_assets, score, confidence.\n\n"
        "Output length limits:\n"
        "- title: 12 words maximum\n"
        "- receiver_problem: 35 words maximum\n"
        "- sender_capability: 35 words maximum\n"
        "- business_impact: 30 words maximum\n"
        "- why_now: 25 words maximum\n"
        "- article_angle: 25 words maximum\n"
        "- score.rationale: 18 words maximum\n"
        "- sender_evidence_ids: 1 to 3 ids from the evidence pack\n"
        "- receiver_evidence_ids: 1 to 3 ids from the evidence pack\n"
        "- recommended_sender_assets and recommended_receiver_assets: at most 1 item each\n\n"
        "Return this exact top-level shape:\n"
        "{\"opportunity_topics\": [...], \"warnings\": []}\n\n"
        f"Pair evidence payload:\n{json.dumps(prompt_payload, ensure_ascii=False, indent=2)}"
    )


def call_unsloth_opportunity_map(
    prompt: str,
    *,
    base_url: str,
    model: str,
    api_key_env: str,
    timeout: float,
    temperature: float,
    max_completion_tokens: int,
) -> dict[str, Any]:
    api_key = os.environ.get(api_key_env)
    if not api_key:
        raise B2BOpportunityError(f"Missing {api_key_env}. Set it before using --provider unsloth.")
    headers = {"Authorization": f"Bearer {api_key}"}
    request = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Return only structured pair-opportunity data grounded in provided evidence."},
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
                    "name": "submit_pair_opportunity_map",
                    "description": "Submit the ranked B2B opportunity map.",
                    "parameters": opportunity_map_json_schema(),
                },
            }
        ],
        "tool_choice": {"type": "function", "function": {"name": "submit_pair_opportunity_map"}},
    }
    url = f"{base_url.rstrip('/')}/chat/completions"
    try:
        response = httpx.post(url, json=request, headers=headers, timeout=timeout)
        if response.status_code == 422:
            return call_unsloth_json_fallback(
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
        raise B2BOpportunityError(
            f"Unsloth request timed out after {timeout:.0f}s. Lower candidate/evidence counts or increase --timeout."
        ) from exc
    except httpx.HTTPError as exc:
        raise B2BOpportunityError(f"Failed to call Unsloth at {base_url}: {exc}") from exc

    payload = response.json()
    parsed = parse_openai_compatible_response(payload)
    if parsed is None:
        return call_unsloth_json_fallback(
            prompt,
            base_url=base_url,
            model=model,
            headers=headers,
            timeout=timeout,
            temperature=temperature,
            max_completion_tokens=max_completion_tokens,
        )
    return parsed


def call_unsloth_json_fallback(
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
        raise B2BOpportunityError(f"Failed to call Unsloth JSON fallback at {base_url}: {exc}") from exc
    payload = response.json()
    parsed = parse_openai_compatible_response(payload)
    if parsed is None:
        reason = response_finish_reason(payload)
        if reason == "length":
            raise B2BOpportunityError(
                "Unsloth returned truncated JSON. Rerun with a larger --max-completion-tokens value "
                "or reduce --max-evidence-per-pack."
            )
        raise B2BOpportunityError(
            "Unsloth returned malformed JSON. Try --max-completion-tokens 8192 or "
            "--max-evidence-per-pack 2 for a smaller prompt."
        )
    return parsed


def parse_openai_compatible_response(payload: dict[str, Any]) -> dict[str, Any] | None:
    choices = payload.get("choices")
    first_choice = choices[0] if isinstance(choices, list) and choices else {}
    message = first_choice.get("message") if isinstance(first_choice, dict) else {}
    if not isinstance(message, dict):
        return None
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        function = tool_calls[0].get("function") if isinstance(tool_calls[0], dict) else {}
        arguments = function.get("arguments") if isinstance(function, dict) else None
        if isinstance(arguments, str):
            return parse_json_object(arguments)
        if isinstance(arguments, dict):
            return arguments
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return parse_json_object(content)
    return None


def parse_json_object(raw_text: str) -> dict[str, Any] | None:
    candidates = [clean_llm_json_text(raw_text)]
    extracted = extract_json_object_text(raw_text)
    if extracted and extracted not in candidates:
        candidates.append(extracted)
    for candidate in candidates:
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def clean_llm_json_text(raw_text: str) -> str:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def extract_json_object_text(raw_text: str) -> str | None:
    cleaned = clean_llm_json_text(raw_text)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        return None
    return cleaned[start : end + 1]


def response_finish_reason(payload: dict[str, Any]) -> str:
    choices = payload.get("choices")
    first_choice = choices[0] if isinstance(choices, list) and choices else {}
    reason = first_choice.get("finish_reason") if isinstance(first_choice, dict) else ""
    return str(reason or "")


def build_mock_opportunity_map(prompt_payload: dict[str, Any]) -> dict[str, Any]:
    topics = []
    sender_assets = prompt_payload.get("sender", {}).get("assets", [])
    receiver_assets = prompt_payload.get("receiver", {}).get("assets", [])
    for rank, pack in enumerate(prompt_payload.get("evidence_packs", [])[:TARGET_TOPIC_COUNT], start=1):
        sender_evidence = pack.get("sender_evidence", [])
        receiver_evidence = pack.get("receiver_evidence", [])
        topics.append(
            {
                "topic_id": slugify(pack.get("title") or f"opportunity-{rank}"),
                "evidence_pack_id": pack.get("pack_id"),
                "rank": rank,
                "selected_for_article": rank <= ARTICLE_TOPIC_COUNT,
                "title": pack.get("title") or f"Opportunity {rank}",
                "receiver_problem": summarize_evidence(receiver_evidence, fallback="Receiver has a relevant business priority."),
                "sender_capability": summarize_evidence(sender_evidence, fallback="Sender has a relevant capability."),
                "business_impact": "Potential to improve receiver operations by applying sender capabilities to the cited business context.",
                "why_now": "The receiver evidence indicates current operational, strategic, or market pressure.",
                "article_angle": f"How {prompt_payload['sender']['company_id']} can support {prompt_payload['receiver']['company_id']} with {pack.get('title', 'targeted capability')}.",
                "sender_evidence_ids": [item.get("evidence_id") for item in sender_evidence[:3] if item.get("evidence_id")],
                "receiver_evidence_ids": [item.get("evidence_id") for item in receiver_evidence[:3] if item.get("evidence_id")],
                "recommended_sender_assets": [
                    {
                        "asset_id": asset.get("asset_id"),
                        "usage": asset.get("selected_for") or "supporting_sender_visual",
                        "reason": "Curated sender visual asset for this opportunity.",
                    }
                    for asset in sender_assets[:1]
                    if asset.get("asset_id")
                ],
                "recommended_receiver_assets": [
                    {
                        "asset_id": asset.get("asset_id"),
                        "usage": asset.get("selected_for") or "supporting_receiver_visual",
                        "reason": "Curated receiver visual asset for this opportunity.",
                    }
                    for asset in receiver_assets[:1]
                    if asset.get("asset_id")
                ],
                "score": {
                    "total": float(pack.get("score") or 0.0),
                    "receiver_need": 7.0,
                    "sender_fit": 7.0,
                    "evidence_strength": min(len(sender_evidence) + len(receiver_evidence), 8),
                    "asset_support": float(bool(sender_assets) + bool(receiver_assets)),
                    "rationale": "Mock score based on deterministic evidence-pack ranking.",
                },
                "confidence": "medium",
            }
        )
    return {"opportunity_topics": topics, "warnings": ["Mock provider output. Use provider=unsloth for LLM synthesis."]}


def normalize_pair_opportunity_report(
    raw_output: dict[str, Any],
    *,
    sender_profile: dict[str, Any],
    receiver_profile: dict[str, Any],
    evidence_packs: tuple[EvidencePack, ...],
    provider: str,
    model: str,
    prompt_payload: dict[str, Any],
    fill_missing: bool = True,
) -> PairOpportunityReport:
    valid_sender_evidence = set(evidence_lookup(sender_profile))
    valid_receiver_evidence = set(evidence_lookup(receiver_profile))
    valid_sender_assets = valid_asset_ids(sender_profile)
    valid_receiver_assets = valid_asset_ids(receiver_profile)
    pack_by_id = {pack.pack_id: pack for pack in evidence_packs}
    warnings = [str(item) for item in raw_output.get("warnings", []) if isinstance(item, str)]

    normalized_topics: list[OpportunityTopic] = []
    for index, raw_topic in enumerate(raw_output.get("opportunity_topics", []), start=1):
        if not isinstance(raw_topic, dict):
            warnings.append(f"Dropped non-object opportunity topic at index {index}.")
            continue
        pack_id = str(raw_topic.get("evidence_pack_id") or "")
        pack = pack_by_id.get(pack_id) or (evidence_packs[index - 1] if index - 1 < len(evidence_packs) else None)
        sender_ids, removed_sender = filter_valid_ids(raw_topic.get("sender_evidence_ids"), valid_sender_evidence)
        receiver_ids, removed_receiver = filter_valid_ids(raw_topic.get("receiver_evidence_ids"), valid_receiver_evidence)
        if removed_sender:
            warnings.append(f"Removed invalid sender evidence ids from topic {index}: {', '.join(removed_sender)}")
        if removed_receiver:
            warnings.append(f"Removed invalid receiver evidence ids from topic {index}: {', '.join(removed_receiver)}")
        if not sender_ids and pack:
            sender_ids = pack.sender_evidence_ids[:3]
        if not receiver_ids and pack:
            receiver_ids = pack.receiver_evidence_ids[:3]
        if not sender_ids or not receiver_ids:
            warnings.append(f"Dropped weak topic {index}: missing sender or receiver evidence.")
            continue

        sender_assets, removed_sender_assets = normalize_assets(
            raw_topic.get("recommended_sender_assets"),
            valid_asset_ids=valid_sender_assets,
            role="sender",
        )
        receiver_assets, removed_receiver_assets = normalize_assets(
            raw_topic.get("recommended_receiver_assets"),
            valid_asset_ids=valid_receiver_assets,
            role="receiver",
        )
        if removed_sender_assets:
            warnings.append(f"Removed invalid sender asset ids from topic {index}: {', '.join(removed_sender_assets)}")
        if removed_receiver_assets:
            warnings.append(f"Removed invalid receiver asset ids from topic {index}: {', '.join(removed_receiver_assets)}")

        score = normalize_score(raw_topic.get("score"), fallback_total=pack.score if pack else 0.0)
        normalized_topics.append(
            OpportunityTopic(
                topic_id=slugify(str(raw_topic.get("topic_id") or raw_topic.get("title") or f"topic-{index}")),
                rank=index,
                selected_for_article=index <= ARTICLE_TOPIC_COUNT,
                title=clean_text(str(raw_topic.get("title") or (pack.title if pack else f"Opportunity {index}"))),
                receiver_problem=clean_text(str(raw_topic.get("receiver_problem") or "")),
                sender_capability=clean_text(str(raw_topic.get("sender_capability") or "")),
                business_impact=clean_text(str(raw_topic.get("business_impact") or "")),
                why_now=clean_text(str(raw_topic.get("why_now") or "")),
                article_angle=clean_text(str(raw_topic.get("article_angle") or "")),
                sender_evidence_ids=sender_ids,
                receiver_evidence_ids=receiver_ids,
                recommended_sender_assets=sender_assets,
                recommended_receiver_assets=receiver_assets,
                score=score,
                confidence=normalize_confidence(raw_topic.get("confidence"), score.total),
                evidence_pack_id=pack.pack_id if pack else pack_id,
            )
        )

    normalized_topics = sorted(normalized_topics, key=lambda topic: topic.score.total, reverse=True)
    if fill_missing and len(normalized_topics) < TARGET_TOPIC_COUNT:
        warnings.append(f"Filled {TARGET_TOPIC_COUNT - len(normalized_topics)} missing topic(s) from deterministic packs.")
        filler_report = build_mock_opportunity_map(prompt_payload)
        existing_pack_ids = {topic.evidence_pack_id for topic in normalized_topics}
        for raw_topic in filler_report["opportunity_topics"]:
            if len(normalized_topics) >= TARGET_TOPIC_COUNT:
                break
            if raw_topic.get("evidence_pack_id") in existing_pack_ids:
                continue
            filler = normalize_pair_opportunity_report(
                {"opportunity_topics": [raw_topic], "warnings": []},
                sender_profile=sender_profile,
                receiver_profile=receiver_profile,
                evidence_packs=evidence_packs,
                provider=provider,
                model=model,
                prompt_payload=prompt_payload,
                fill_missing=False,
            ).opportunity_topics
            if filler:
                normalized_topics.append(filler[0])
                existing_pack_ids.add(filler[0].evidence_pack_id)

    ranked_topics = tuple(
        replace(
            topic,
            rank=rank,
            selected_for_article=rank <= ARTICLE_TOPIC_COUNT,
            topic_id=f"topic_{rank:02d}_{slugify(topic.title, max_length=48)}",
        )
        for rank, topic in enumerate(normalized_topics[:TARGET_TOPIC_COUNT], start=1)
    )
    return PairOpportunityReport(
        sender_id=str(sender_profile.get("company_id") or ""),
        receiver_id=str(receiver_profile.get("company_id") or ""),
        generated_at=now_utc(),
        provider=provider,
        model=model,
        sender_source_pdf=str(sender_profile.get("source_pdf") or ""),
        receiver_source_pdf=str(receiver_profile.get("source_pdf") or ""),
        evidence_packs=evidence_packs,
        opportunity_topics=ranked_topics,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def filter_valid_ids(raw_ids: Any, valid_ids: set[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    ids = tuple(str(item) for item in raw_ids if isinstance(item, str)) if isinstance(raw_ids, list | tuple) else ()
    kept = tuple(item for item in ids if item in valid_ids)
    removed = tuple(item for item in ids if item and item not in valid_ids)
    return kept, removed


def normalize_assets(raw_assets: Any, *, valid_asset_ids: set[str], role: str) -> tuple[tuple[PairAssetRecommendation, ...], tuple[str, ...]]:
    assets: list[PairAssetRecommendation] = []
    removed: list[str] = []
    if not isinstance(raw_assets, list):
        return (), ()
    for raw_asset in raw_assets:
        if not isinstance(raw_asset, dict):
            continue
        asset = pair_asset_recommendation_from_dict(raw_asset, role=role)  # type: ignore[arg-type]
        if asset.asset_id not in valid_asset_ids:
            removed.append(asset.asset_id)
            continue
        assets.append(asset)
    return tuple(assets[:3]), tuple(removed)


def valid_asset_ids(profile: dict[str, Any]) -> set[str]:
    return {
        str(asset.get("asset_id"))
        for asset in profile.get("visual_assets", [])
        if isinstance(asset, dict) and asset.get("asset_id")
    }


def normalize_score(raw_score: Any, *, fallback_total: float) -> OpportunityScore:
    score = raw_score if isinstance(raw_score, dict) else {}
    total = float_value(score.get("total"), fallback_total)
    return OpportunityScore(
        total=round(total, 3),
        receiver_need=round(float_value(score.get("receiver_need"), min(total, 10.0)), 3),
        sender_fit=round(float_value(score.get("sender_fit"), min(total, 10.0)), 3),
        evidence_strength=round(float_value(score.get("evidence_strength"), 5.0), 3),
        asset_support=round(float_value(score.get("asset_support"), 0.0), 3),
        rationale=clean_text(str(score.get("rationale") or "Score normalized from evidence-pack ranking.")),
    )


def float_value(value: Any, fallback: float) -> float:
    return float(value) if isinstance(value, int | float) else fallback


def normalize_confidence(value: Any, score: float) -> str:
    normalized = str(value or "").lower()
    if normalized in {"high", "medium", "low"}:
        return normalized
    if score >= 28:
        return "high"
    if score >= 20:
        return "medium"
    return "low"


def summarize_evidence(evidence: list[dict[str, Any]], *, fallback: str) -> str:
    text = " ".join(str(item.get("text") or "") for item in evidence[:2])
    return truncate_text(text or fallback, max_length=520)


def truncate_text(value: str, *, max_length: int) -> str:
    cleaned = clean_text(value)
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[:max_length].rsplit(" ", 1)[0] + "..."


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def slugify(value: str, *, max_length: int = 80) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    slug = re.sub(r"-+", "-", slug)
    return slug[:max_length].strip("-") or "item"


def opportunity_report_to_markdown(report: PairOpportunityReport) -> str:
    lines = [
        f"# B2B Opportunity Map: {report.sender_id} -> {report.receiver_id}",
        "",
        f"- Provider: {report.provider}",
        f"- Model: {report.model}",
        f"- Sender source: {report.sender_source_pdf}",
        f"- Receiver source: {report.receiver_source_pdf}",
        f"- Topics: {len(report.opportunity_topics)}",
        "",
    ]
    if report.warnings:
        lines.append("## Warnings")
        lines.extend(f"- {warning}" for warning in report.warnings)
        lines.append("")

    lines.append("## Ranked Opportunity Topics")
    for topic in report.opportunity_topics:
        marker = "article candidate" if topic.selected_for_article else "reserve"
        lines.append(f"### {topic.rank}. {topic.title} ({marker})")
        lines.append(f"- Confidence: {topic.confidence}")
        lines.append(f"- Score: {topic.score.total} - {topic.score.rationale}")
        lines.append(f"- Receiver problem: {topic.receiver_problem}")
        lines.append(f"- Sender capability: {topic.sender_capability}")
        lines.append(f"- Business impact: {topic.business_impact}")
        lines.append(f"- Why now: {topic.why_now}")
        lines.append(f"- Article angle: {topic.article_angle}")
        lines.append(f"- Sender evidence: {', '.join(topic.sender_evidence_ids)}")
        lines.append(f"- Receiver evidence: {', '.join(topic.receiver_evidence_ids)}")
        if topic.recommended_sender_assets:
            lines.append("- Sender assets: " + ", ".join(asset.asset_id for asset in topic.recommended_sender_assets))
        if topic.recommended_receiver_assets:
            lines.append("- Receiver assets: " + ", ".join(asset.asset_id for asset in topic.recommended_receiver_assets))
        lines.append("")
    return "\n".join(lines)


def write_pair_opportunity_report(report: PairOpportunityReport, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{slugify(report.sender_id)}_{slugify(report.receiver_id)}_opportunity_map"
    json_path = output_dir / f"{stem}.json"
    markdown_path = output_dir / f"{stem}.md"
    json_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    markdown_path.write_text(opportunity_report_to_markdown(report), encoding="utf-8")
    return json_path, markdown_path
