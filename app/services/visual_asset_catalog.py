from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import httpx

from app.schemas.b2b_article import ArticleAsset
from app.schemas.pdf_context import json_ready
from app.services.b2b_opportunity_matcher import (
    DEFAULT_UNSLOTH_API_KEY_ENV,
    DEFAULT_UNSLOTH_BASE_URL,
    DEFAULT_UNSLOTH_MODEL,
    parse_openai_compatible_response,
    response_finish_reason,
)

AssetCatalogProvider = Literal["deterministic", "unsloth"]
AssetRanker = Callable[..., tuple[list[dict[str, str]], tuple[str, ...]]]

DEFAULT_ASSET_CATALOG_MAX_COMPLETION_TOKENS = 2048

GENERIC_RAW_PREFIXES = (
    "Raw image extracted from the PDF.",
    "Raw extracted image.",
)

KNOWN_COMPANY_ALIASES = {
    "sap": ("sap", "sap se", "sap business ai"),
    "dhl": ("dhl", "dhl group", "deutsche post dhl", "deutsche post"),
}

REFERENCE_LOGO_CONTEXT_TERMS = (
    "customer",
    "customers",
    "client",
    "clients",
    "reference",
    "references",
    "partner",
    "partners",
    "case study",
    "case studies",
    "trusted by",
)

GENERIC_COMPANY_ALIAS_TOKENS = {
    "ai",
    "business",
    "company",
    "corp",
    "corporation",
    "group",
    "holdings",
    "inc",
    "limited",
    "ltd",
    "plc",
    "se",
    "the",
}


def write_parsed_image_catalog(images: Any, output_path: Path, *, role: str) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records = [parsed_image_record(image, role=role) for image in list_values(images)]
    output_path.write_text(
        json.dumps({"schema_name": "parsed_image_catalog_v1", "role": role, "image_count": len(records), "images": records}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return output_path


def write_top_asset_catalog(
    *,
    sender_profile: Any,
    receiver_profile: Any,
    output_path: Path,
    limit: int = 20,
    provider: AssetCatalogProvider = "deterministic",
    base_url: str = DEFAULT_UNSLOTH_BASE_URL,
    model: str = DEFAULT_UNSLOTH_MODEL,
    api_key_env: str = DEFAULT_UNSLOTH_API_KEY_ENV,
    timeout: float = 600.0,
    temperature: float = 0.0,
    max_completion_tokens: int = DEFAULT_ASSET_CATALOG_MAX_COMPLETION_TOKENS,
    llm_ranker: AssetRanker | None = None,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sender_assets = [
        record_with_profile_company_id(curated_asset_record(asset, role="sender"), sender_profile)
        for asset in profile_assets(sender_profile)
    ]
    receiver_assets = [
        record_with_profile_company_id(curated_asset_record(asset, role="receiver"), receiver_profile)
        for asset in profile_assets(receiver_profile)
    ]
    ranked, warnings = rank_top_assets(
        sender_assets=sender_assets,
        receiver_assets=receiver_assets,
        limit=max(limit, 0),
        provider=provider,
        base_url=base_url,
        model=model,
        api_key_env=api_key_env,
        timeout=timeout,
        temperature=temperature,
        max_completion_tokens=max_completion_tokens,
        llm_ranker=llm_ranker,
    )
    public_ranked = [public_visual_asset_record(asset) for asset in ranked]
    output_path.write_text(
        json.dumps(
            {
                "schema_name": "top_visual_assets_v1",
                "ranking_provider": provider,
                "asset_count": len(public_ranked),
                "warnings": list(warnings),
                "assets": public_ranked,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return output_path


def rank_top_assets(
    *,
    sender_assets: list[dict[str, Any]],
    receiver_assets: list[dict[str, Any]],
    limit: int,
    provider: AssetCatalogProvider,
    base_url: str,
    model: str,
    api_key_env: str,
    timeout: float,
    temperature: float,
    max_completion_tokens: int,
    llm_ranker: AssetRanker | None = None,
) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    warnings: list[str] = []
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()

    for role, assets in (("sender", sender_assets), ("receiver", receiver_assets)):
        company_id = profile_company_id_from_records(assets)
        logo, fallback_used, logo_warnings = select_logo_record(assets, role=role, company_id=company_id)
        warnings.extend(logo_warnings)
        if logo is None:
            warnings.append(f"No verified {role} logo was available for the top asset catalog.")
            continue
        logo = dict(logo)
        logo["catalog_role"] = f"{role}_logo"
        logo["logo_fallback"] = fallback_used
        logo["selection_source"] = "deterministic_logo_selection"
        validation = logo_validation_result(logo, company_id=company_id, role=role)
        logo["logo_owner"] = validation["owner"]
        logo["logo_confidence"] = validation["confidence"]
        logo["selection_reason"] = (
            f"Verified {role} logo fallback by ownership evidence: {validation['reason']}"
            if fallback_used
            else f"Verified {role} logo asset: {validation['reason']}"
        )
        add_unique_record(selected, seen, logo)

    remaining_slots = max(limit - len(selected), 0)
    if remaining_slots <= 0:
        return selected[:limit], tuple(warnings)

    candidates = [asset for asset in sender_assets + receiver_assets if record_key(asset) not in seen and is_supporting_asset(asset)]
    llm_entries: list[dict[str, str]] = []
    if provider == "unsloth" and candidates:
        try:
            if llm_ranker is not None:
                llm_entries, llm_warnings = llm_ranker(candidates=candidates, limit=remaining_slots)
            else:
                llm_entries, llm_warnings = rank_supporting_assets_with_unsloth(
                    candidates=candidates,
                    limit=remaining_slots,
                    base_url=base_url,
                    model=model,
                    api_key_env=api_key_env,
                    timeout=timeout,
                    temperature=temperature,
                    max_completion_tokens=max_completion_tokens,
                )
            warnings.extend(llm_warnings)
        except Exception as exc:
            warnings.append(f"LLM asset ranking failed; used deterministic supporting asset order. Error: {exc}")

    candidate_by_ref = {asset_ref(asset): asset for asset in candidates}
    for entry in llm_entries:
        ref = str(entry.get("ref") or "")
        asset = candidate_by_ref.get(ref)
        if asset is None:
            warnings.append(f"LLM asset ranking returned unknown asset ref: {ref}")
            continue
        ranked = dict(asset)
        ranked["catalog_role"] = "supporting_visual"
        ranked["selection_source"] = "llm_asset_ranking"
        ranked["selection_reason"] = str(entry.get("reason") or "Ranked by LLM as an important supporting visual.")
        ranked["suggested_usage"] = str(entry.get("usage") or "supporting_visual")
        add_unique_record(selected, seen, ranked)
        if len(selected) >= limit:
            return selected[:limit], tuple(warnings)

    for asset in deterministic_supporting_order(candidates):
        ranked = dict(asset)
        ranked.setdefault("catalog_role", "supporting_visual")
        ranked.setdefault("selection_source", "deterministic_asset_ranking")
        ranked.setdefault("selection_reason", "Selected by deterministic fallback ranking.")
        add_unique_record(selected, seen, ranked)
        if len(selected) >= limit:
            break

    return selected[:limit], tuple(warnings)


def select_logo_record(assets: list[dict[str, Any]], *, role: str, company_id: str = "") -> tuple[dict[str, Any] | None, bool, tuple[str, ...]]:
    warnings: list[str] = []
    for asset in assets:
        if not is_logo_candidate_record_shallow(asset):
            continue
        validation = logo_validation_result(asset, company_id=company_id, role=role)
        if validation["verified"]:
            return asset, False, tuple(warnings)
        warnings.append(rejected_logo_warning(asset, role=role, company_id=company_id, validation=validation))

    for asset in assets:
        if is_logo_candidate_record_shallow(asset):
            continue
        validation = logo_validation_result(asset, company_id=company_id, role=role)
        if validation["verified"]:
            return asset, True, tuple(warnings)

    return None, False, tuple(warnings)


def logo_fallback_sort_key(asset: dict[str, Any]) -> tuple[float, int, float, int]:
    width = int_or_none(asset.get("width")) or 0
    height = int_or_none(asset.get("height")) or 0
    aspect = (width / height) if height else 0.0
    logoish_shape = 1 if width >= height and 1.5 <= aspect <= 8 else 0
    return (float_value(asset.get("score")), logoish_shape, aspect, 1 if has_path(asset) else 0)


def deterministic_supporting_order(assets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        assets,
        key=lambda item: (
            visual_importance_score(item),
            float_value(item.get("score")),
            1 if has_path(item) else 0,
            str(item.get("role") or ""),
            str(item.get("asset_id") or ""),
        ),
        reverse=True,
    )


def visual_importance_score(asset: dict[str, Any]) -> float:
    asset_type = str(asset.get("asset_type") or "").lower()
    selected_for = str(asset.get("selected_for") or "").lower()
    caption = f"{asset.get('caption') or ''} {asset.get('description') or ''} {asset.get('_source_context') or ''}".lower()
    score = 0.0
    if asset_type in {"chart_or_diagram", "product_screenshot", "table_image"}:
        score += 4
    if asset_type == "people_photo":
        score += 2
    if selected_for in {"supporting_chart", "sender_product_visual", "receiver_technology_visual", "supporting_data_table"}:
        score += 3
    if any(term in caption for term in ("growth", "cost", "automation", "network", "capacity", "logistics", "ai", "analytics", "operations")):
        score += 2
    width = int_or_none(asset.get("width")) or 0
    height = int_or_none(asset.get("height")) or 0
    if width >= 300 and height >= 150:
        score += 1
    if width < 80 or height < 40:
        score -= 3
    return score


def rank_supporting_assets_with_unsloth(
    *,
    candidates: list[dict[str, Any]],
    limit: int,
    base_url: str,
    model: str,
    api_key_env: str,
    timeout: float,
    temperature: float,
    max_completion_tokens: int,
) -> tuple[list[dict[str, str]], tuple[str, ...]]:
    api_key = os.environ.get(api_key_env)
    if not api_key:
        return [], (f"Missing {api_key_env}; used deterministic supporting asset ranking.",)
    prompt = build_asset_ranking_prompt(candidates=candidates, limit=limit)
    request = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": "Rank B2B marketing visual assets from metadata only. Return valid JSON only.",
            },
            {"role": "user", "content": prompt},
        ],
        "stream": False,
        "temperature": temperature,
        "max_tokens": max_completion_tokens,
        "max_completion_tokens": max_completion_tokens,
        "enable_thinking": False,
        "reasoning_effort": "none",
    }
    response = httpx.post(
        f"{base_url.rstrip('/')}/chat/completions",
        json=request,
        headers={"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    response.raise_for_status()
    payload = response.json()
    parsed = parse_openai_compatible_response(payload) or parse_json_object_from_text(payload)
    if not isinstance(parsed, dict):
        reason = response_finish_reason(payload)
        return [], (f"LLM asset ranking returned malformed JSON; finish_reason={reason or 'unknown'}.",)
    ranked = parsed.get("ranked_assets")
    warnings = tuple(str(item) for item in parsed.get("warnings", []) if isinstance(item, str))
    if not isinstance(ranked, list):
        return [], warnings + ("LLM asset ranking response did not include ranked_assets list.",)
    entries: list[dict[str, str]] = []
    for item in ranked[:limit]:
        if not isinstance(item, dict):
            continue
        entries.append(
            {
                "ref": str(item.get("ref") or ""),
                "usage": str(item.get("usage") or ""),
                "reason": str(item.get("reason") or ""),
            }
        )
    return entries, warnings


def build_asset_ranking_prompt(*, candidates: list[dict[str, Any]], limit: int) -> str:
    payload = [
        {
            "ref": asset_ref(asset),
            "role": asset.get("role"),
            "asset_id": asset.get("asset_id"),
            "asset_type": asset.get("asset_type"),
            "selected_for": asset.get("selected_for"),
            "page_number": asset.get("page_number"),
            "caption": asset.get("caption"),
            "description": asset.get("description"),
            "width": asset.get("width"),
            "height": asset.get("height"),
        }
        for asset in candidates[:60]
    ]
    return (
        "Select the most useful supporting images for a tailored B2B marketing article/pamphlet.\n"
        "You only have captions, aggregated descriptions, page, size, and type metadata; you cannot inspect pixels.\n"
        "Logos are handled separately and should not be selected here.\n"
        "Prefer visuals that help a user edit or illustrate the article: charts, product screens, process/network graphics, "
        "logistics operations visuals, strategic diagrams, and concrete business context.\n"
        "Avoid tiny decorative fragments, page furniture, repeated navigation, generic icons, or assets whose context is unclear.\n"
        "Return JSON only with this shape:\n"
        "{\"ranked_assets\":[{\"ref\":\"sender:asset_00001\",\"usage\":\"supporting_chart\",\"reason\":\"short reason\"}],\"warnings\":[]}\n"
        f"Return at most {limit} ranked assets.\n\n"
        f"Candidates:\n{json.dumps(payload, ensure_ascii=False, indent=2)}"
    )


def parse_json_object_from_text(payload: dict[str, Any]) -> dict[str, Any] | None:
    choices = payload.get("choices") if isinstance(payload, dict) else None
    if not isinstance(choices, list) or not choices:
        return None
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        return None
    start = content.find("{")
    end = content.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(content[start : end + 1])
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def asset_ref(asset: dict[str, Any]) -> str:
    return f"{asset.get('role')}:{asset.get('asset_id')}"


def record_key(asset: dict[str, Any]) -> str:
    return asset_ref(asset)


def add_unique_record(selected: list[dict[str, Any]], seen: set[str], asset: dict[str, Any]) -> None:
    key = record_key(asset)
    if not key or key in seen:
        return
    seen.add(key)
    selected.append(asset)


def enforce_required_article_assets(
    existing_assets: tuple[ArticleAsset, ...],
    *,
    sender_profile: Any,
    receiver_profile: Any,
    additional_image_count: int,
    required_asset_count: int,
    warnings: list[str],
) -> tuple[ArticleAsset, ...]:
    selected: list[ArticleAsset] = []
    seen: set[tuple[str, str]] = set()

    for role, profile in (("sender", sender_profile), ("receiver", receiver_profile)):
        logo, fallback_used = select_logo_asset(profile, role=role, warnings=warnings)
        if logo is None:
            warnings.append(f"No verified {role} logo asset was available.")
            continue
        if fallback_used:
            warnings.append(f"Used verified non-logo-classified {role} visual asset as logo fallback.")
        add_unique_asset(selected, seen, logo)

    for asset in existing_assets:
        if "logo" in asset.usage.lower() and not article_asset_has_verified_logo(asset, sender_profile=sender_profile, receiver_profile=receiver_profile):
            warnings.append(f"Removed unverified {asset.role} logo asset from article assets: {asset.asset_id}")
            continue
        add_unique_asset(selected, seen, asset)

    current_supporting_count = sum(1 for asset in selected if "logo" not in asset.usage.lower())
    needed_for_required_count = max(required_asset_count - len(selected), 0)
    needed_for_supporting_count = max(additional_image_count - current_supporting_count, 0)
    supporting_needed = max(needed_for_required_count, needed_for_supporting_count)
    if supporting_needed > 0:
        for asset in select_supporting_assets(
            sender_profile=sender_profile,
            receiver_profile=receiver_profile,
            seen=seen,
            limit=supporting_needed,
        ):
            add_unique_asset(selected, seen, asset)

    if len(selected) < required_asset_count:
        warnings.append(
            f"Only {len(selected)} article asset(s) available after enforcing required asset count {required_asset_count}."
        )
    return tuple(selected)


def select_logo_asset(profile: Any, *, role: str, warnings: list[str] | None = None) -> tuple[ArticleAsset | None, bool]:
    warnings = warnings if warnings is not None else []
    company_id = profile_company_id(profile)
    assets = [record_with_profile_company_id(curated_asset_record(asset, role=role), profile) for asset in profile_assets(profile)]
    for asset in assets:
        if not is_logo_candidate_record_shallow(asset):
            continue
        validation = logo_validation_result(asset, company_id=company_id, role=role)
        if validation["verified"]:
            return article_asset_from_record(asset, role=role, usage=f"{role}_logo", reason=f"Selected verified {role} logo asset: {validation['reason']}"), False
        warnings.append(rejected_logo_warning(asset, role=role, company_id=company_id, validation=validation))

    for asset in assets:
        if is_logo_candidate_record_shallow(asset):
            continue
        validation = logo_validation_result(asset, company_id=company_id, role=role)
        if validation["verified"]:
            return article_asset_from_record(
                asset,
                role=role,
                usage=f"{role}_logo_fallback",
                reason=f"Non-logo-classified visual used as verified {role} logo fallback: {validation['reason']}",
            ), True

    return None, False


def select_supporting_assets(
    *,
    sender_profile: Any,
    receiver_profile: Any,
    seen: set[tuple[str, str]],
    limit: int,
) -> tuple[ArticleAsset, ...]:
    candidates = [curated_asset_record(asset, role="sender") for asset in profile_assets(sender_profile)]
    candidates.extend(curated_asset_record(asset, role="receiver") for asset in profile_assets(receiver_profile))
    ranked = sorted(candidates, key=lambda item: (is_supporting_asset(item), float_value(item.get("score")), has_path(item)), reverse=True)
    selected: list[ArticleAsset] = []
    for record in ranked:
        role = str(record.get("role") or "")
        asset_id = str(record.get("asset_id") or "")
        if not role or not asset_id or (role, asset_id) in seen:
            continue
        selected.append(
            article_asset_from_record(
                record,
                role=role,
                usage="supporting_visual",
                reason="Selected supporting visual from curated asset catalog.",
            )
        )
        if len(selected) >= limit:
            break
    return tuple(selected)


def article_asset_has_verified_logo(
    asset: ArticleAsset,
    *,
    sender_profile: Any,
    receiver_profile: Any,
) -> bool:
    profile = sender_profile if asset.role == "sender" else receiver_profile
    lookup = {str(record.get("asset_id") or ""): record for record in profile_asset_records(profile, role=asset.role)}
    record = lookup.get(asset.asset_id)
    if record is None:
        return False
    validation = logo_validation_result(record, company_id=profile_company_id(profile), role=asset.role)
    return bool(validation["verified"])


def profile_asset_records(profile: Any, *, role: str) -> list[dict[str, Any]]:
    return [record_with_profile_company_id(curated_asset_record(asset, role=role), profile) for asset in profile_assets(profile)]


def record_with_profile_company_id(record: dict[str, Any], profile: Any) -> dict[str, Any]:
    if str(record.get("company_id") or "").strip():
        return record
    enriched = dict(record)
    enriched["company_id"] = profile_company_id(profile)
    return enriched


def profile_company_id(profile: Any) -> str:
    return str(get_value(profile, "company_id") or "").strip()


def profile_company_id_from_records(records: list[dict[str, Any]]) -> str:
    for record in records:
        company_id = str(record.get("company_id") or "").strip()
        if company_id:
            return company_id
    return ""


def is_logo_candidate_record(record: dict[str, Any]) -> bool:
    asset_type = str(record.get("asset_type") or "").lower()
    selected_for = str(record.get("selected_for") or "").lower()
    if asset_type == "logo" or selected_for.endswith("_logo"):
        return True
    visual_text = normalized_logo_text(logo_visual_text(record))
    return "logo" in visual_text and bool(matched_company_alias(visual_text, company_aliases(record.get("company_id"))))


def logo_validation_result(record: dict[str, Any], *, company_id: str, role: str) -> dict[str, Any]:
    aliases = company_aliases(company_id or record.get("company_id"))
    visual_text = normalized_logo_text(logo_visual_text(record))
    context_text = normalized_logo_text(logo_context_text(record))
    combined_text = " ".join(part for part in (visual_text, context_text) if part)
    owner = matched_company_alias(visual_text, aliases)
    context_owner = matched_company_alias(context_text, aliases)
    has_logo_signal = has_logo_word(record, visual_text=visual_text)
    has_reference_context = any(term in combined_text for term in REFERENCE_LOGO_CONTEXT_TERMS)

    if owner and has_logo_signal:
        confidence = 0.95 if not has_reference_context else 0.82
        return {
            "verified": True,
            "confidence": confidence,
            "owner": owner,
            "reason": f"visual text mentions expected owner '{owner}' and logo/brand-mark evidence",
        }

    if owner and is_logo_candidate_record_shallow(record):
        confidence = 0.86 if not has_reference_context else 0.74
        return {
            "verified": confidence >= 0.8,
            "confidence": confidence,
            "owner": owner,
            "reason": f"logo-classified visual text mentions expected owner '{owner}'",
        }

    if context_owner and is_logo_candidate_record_shallow(record):
        return {
            "verified": False,
            "confidence": 0.45,
            "owner": context_owner,
            "reason": (
                f"context mentions expected owner '{context_owner}', but the visual text does not; "
                "this may be a customer/reference logo"
            ),
        }

    return {
        "verified": False,
        "confidence": 0.0,
        "owner": "",
        "reason": "no expected company alias was found in visual logo text",
    }


def company_aliases(value: Any) -> tuple[str, ...]:
    normalized = normalized_logo_text(str(value or ""))
    aliases: list[str] = []
    if normalized in KNOWN_COMPANY_ALIASES:
        aliases.extend(KNOWN_COMPANY_ALIASES[normalized])
    if normalized:
        aliases.append(normalized)
        aliases.extend(
            token
            for token in normalized.split()
            if len(token) >= 3 and token not in GENERIC_COMPANY_ALIAS_TOKENS
        )
    seen: set[str] = set()
    deduped: list[str] = []
    for alias in aliases:
        cleaned = normalized_logo_text(alias)
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            deduped.append(cleaned)
    return tuple(deduped)


def matched_company_alias(text: str, aliases: tuple[str, ...]) -> str:
    normalized = normalized_logo_text(text)
    for alias in sorted(aliases, key=len, reverse=True):
        if alias and re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", normalized):
            return alias
    return ""


def logo_visual_text(record: dict[str, Any]) -> str:
    return " ".join(
        str(record.get(field) or "")
        for field in (
            "_vlm_caption",
            "_raw_caption",
            "_ocr_text",
            "path",
            "asset_type",
            "selected_for",
            "classification_source",
        )
    )


def logo_context_text(record: dict[str, Any]) -> str:
    return " ".join(str(record.get(field) or "") for field in ("_source_context", "source_pdf"))


def normalized_logo_text(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()


def has_logo_word(record: dict[str, Any], *, visual_text: str) -> bool:
    return is_logo_candidate_record_shallow(record) or any(term in visual_text for term in ("logo", "brand mark", "brandmark"))


def is_logo_candidate_record_shallow(record: dict[str, Any]) -> bool:
    asset_type = str(record.get("asset_type") or "").lower()
    selected_for = str(record.get("selected_for") or "").lower()
    return asset_type == "logo" or selected_for.endswith("_logo")


def rejected_logo_warning(
    record: dict[str, Any],
    *,
    role: str,
    company_id: str,
    validation: dict[str, Any],
) -> str:
    asset_id = str(record.get("asset_id") or record.get("image_id") or "unknown")
    expected = company_id or str(record.get("company_id") or role or "company")
    reason = str(validation.get("reason") or "ownership could not be verified")
    return f"Rejected {role} logo candidate {asset_id} for {expected}: {reason}."


def relative_markdown_path(image_path: str, *, markdown_path: Path) -> str:
    if not image_path:
        return ""
    raw_path = Path(image_path)
    if raw_path.is_absolute():
        target = raw_path
    else:
        target = Path.cwd() / raw_path
    try:
        return Path(os.path.relpath(target, markdown_path.parent.resolve())).as_posix()
    except ValueError:
        return image_path.replace("\\", "/")


def parsed_image_record(image: Any, *, role: str) -> dict[str, Any]:
    source = get_source(image)
    metadata = get_value(image, "metadata") if isinstance(get_value(image, "metadata"), dict) else {}
    caption = review_caption(image, role=role)
    description = review_description(image, role=role)
    return json_ready(
        {
            "image_id": str(get_value(image, "image_id") or ""),
            "company_id": str(get_value(image, "company_id") or ""),
            "role": role,
            "path": str(get_value(image, "path") or ""),
            "caption": caption,
            "description": description,
            "description_source": description_source(image),
            "asset_type": str(get_value(image, "asset_type") or ""),
            "source_pdf": str(source.get("source_pdf") or ""),
            "page_number": source.get("page_number"),
            "bbox": source.get("bbox"),
            "width": get_value(image, "width") or metadata.get("width"),
            "height": get_value(image, "height") or metadata.get("height"),
            "classification_source": str(get_value(image, "classification_source") or metadata.get("classification_source") or ""),
        }
    )


def curated_asset_record(asset: Any, *, role: str | None = None) -> dict[str, Any]:
    source = get_source(asset)
    metadata = get_value(asset, "metadata") if isinstance(get_value(asset, "metadata"), dict) else {}
    asset_role = str(get_value(asset, "role") or role or "")
    source_context = image_source_context(asset)
    ocr_text = image_ocr_text(asset)
    caption = review_caption(asset, role=asset_role)
    description = review_description(asset, role=asset_role)
    return json_ready(
        {
            "asset_id": str(get_value(asset, "asset_id") or ""),
            "image_id": str(get_value(asset, "image_id") or ""),
            "company_id": str(get_value(asset, "company_id") or ""),
            "role": asset_role,
            "asset_type": str(get_value(asset, "asset_type") or ""),
            "selected_for": str(get_value(asset, "selected_for") or ""),
            "path": str(get_value(asset, "path") or ""),
            "caption": caption,
            "description": description,
            "description_source": description_source(asset),
            "source_pdf": str(source.get("source_pdf") or ""),
            "page_number": source.get("page_number"),
            "bbox": source.get("bbox"),
            "width": metadata.get("width"),
            "height": metadata.get("height"),
            "score": float_value(get_value(asset, "score")),
            "classification_source": str(get_value(asset, "classification_source") or metadata.get("classification_source") or ""),
            "_raw_caption": str(get_value(asset, "caption") or ""),
            "_vlm_caption": str(get_value(asset, "vlm_caption") or ""),
            "_ocr_text": ocr_text,
            "_source_context": source_context,
        }
    )


def article_asset_from_record(record: dict[str, Any], *, role: str, usage: str, reason: str) -> ArticleAsset:
    return ArticleAsset(
        asset_id=str(record.get("asset_id") or ""),
        role=role,  # type: ignore[arg-type]
        usage=usage,
        reason=reason,
        path=str(record.get("path") or ""),
        caption=str(record.get("caption") or record.get("description") or ""),
        description=str(record.get("description") or ""),
        asset_type=str(record.get("asset_type") or ""),
        source_pdf=str(record.get("source_pdf") or ""),
        page_number=int_or_none(record.get("page_number")),
    )


def public_visual_asset_record(record: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in record.items()
        if not str(key).startswith("_") and key not in {"source_context", "technical_description", "raw_caption", "vlm_caption", "ocr_text"}
    }


def add_unique_asset(selected: list[ArticleAsset], seen: set[tuple[str, str]], asset: ArticleAsset) -> None:
    key = (asset.role, asset.asset_id)
    if not asset.asset_id or key in seen:
        return
    seen.add(key)
    selected.append(asset)


def profile_assets(profile: Any) -> list[Any]:
    assets = get_value(profile, "visual_assets")
    return list(assets) if isinstance(assets, list | tuple) else []


def list_values(values: Any) -> list[Any]:
    return list(values) if isinstance(values, list | tuple) else []


def get_value(value: Any, field: str) -> Any:
    if isinstance(value, dict):
        return value.get(field)
    return getattr(value, field, None)


def get_source(value: Any) -> dict[str, Any]:
    source = get_value(value, "source")
    if isinstance(source, dict):
        return source
    if is_dataclass(source):
        return asdict(source)
    return {}


def best_caption(value: Any) -> str:
    for field in ("caption", "vlm_caption", "description"):
        text = str(get_value(value, field) or "").strip()
        if text:
            return text
    return ""


def review_caption(value: Any, *, role: str) -> str:
    for field in ("vlm_caption", "caption", "description"):
        text = str(get_value(value, field) or "").strip()
        if not text or is_generic_raw_text(text):
            continue
        if field == "description":
            visual = extract_visual_description(text)
            if visual:
                return shorten_text(visual, max_length=140)
        return shorten_text(text, max_length=140)
    ocr_text = image_ocr_text(value)
    if ocr_text:
        return shorten_text(ocr_text, max_length=140)
    context = image_source_context(value)
    if context:
        return shorten_text(context, max_length=140)
    source = get_source(value)
    page = source.get("page_number")
    company_id = str(get_value(value, "company_id") or role or "company").upper()
    page_text = f"page {page}" if page is not None else "unknown page"
    return f"{company_id} visual from {page_text}"


def review_description(value: Any, *, role: str) -> str:
    vlm_caption = str(get_value(value, "vlm_caption") or "").strip()
    ocr_text = image_ocr_text(value)
    context = image_source_context(value)
    provided_description = str(get_value(value, "description") or "").strip()

    parts: list[str] = []
    if vlm_caption:
        parts.append(f"Visual: {shorten_text(vlm_caption, max_length=220)}.")
    elif provided_description and not is_generic_raw_text(provided_description):
        if is_aggregated_image_description(provided_description):
            parts.append(shorten_text(provided_description, max_length=360))
        else:
            extracted_visual = extract_visual_description(provided_description)
            if extracted_visual:
                parts.append(f"Visual: {shorten_text(extracted_visual, max_length=220)}.")
            else:
                parts.append(shorten_text(provided_description, max_length=260))

    if ocr_text:
        parts.append(f"Visible text: {shorten_text(ocr_text, max_length=220)}.")

    asset_type = str(get_value(value, "asset_type") or "").replace("_", " ").strip()
    if asset_type and asset_type != "raw extracted image":
        parts.append(f"Classified as {asset_type}.")

    if context:
        parts.append(f"Nearby document context: {shorten_text(context, max_length=220)}.")

    if parts:
        return shorten_text(" ".join(parts), max_length=520)

    caption = str(get_value(value, "caption") or "").strip()
    if caption and not is_generic_raw_text(caption):
        return shorten_text(f"Caption indicates this visual is about: {caption}", max_length=320)

    source = get_source(value)
    page = source.get("page_number")
    page_text = f"page {page}" if page is not None else "an unknown page"
    return f"Extracted {role or 'company'} visual from {page_text}; no visual caption or OCR text was available."


def technical_description(value: Any, *, role: str) -> str:
    source = get_source(value)
    metadata = get_value(value, "metadata") if isinstance(get_value(value, "metadata"), dict) else {}
    asset_type = str(get_value(value, "asset_type") or "visual")
    classification_source = str(get_value(value, "classification_source") or metadata.get("classification_source") or "")
    width = get_value(value, "width") or metadata.get("width")
    height = get_value(value, "height") or metadata.get("height")
    page = source.get("page_number")
    pieces = [f"Technical metadata: extracted {role or 'company'} {asset_type.replace('_', ' ')}"]
    if page is not None:
        pieces.append(f"source page {page}")
    if width and height:
        pieces.append(f"image size {width}x{height}px")
    if classification_source:
        pieces.append(f"classification source {classification_source}")
    if classification_source == "raw_extraction" or asset_type == "raw_extracted_image":
        pieces.append("no pixel-level VLM classification was available for this record")
    return "; ".join(pieces) + "."


def description_source(value: Any) -> str:
    classification_source = str(get_value(value, "classification_source") or "")
    sources: list[str] = []
    if classification_source == "vlm" or str(get_value(value, "vlm_caption") or "").strip():
        sources.append("vlm")
    if image_ocr_text(value):
        sources.append("ocr")
    if image_source_context(value):
        sources.append("source_context")
    description = str(get_value(value, "description") or "").strip()
    if description and not is_generic_raw_text(description):
        sources.append("provided_description")
    caption = str(get_value(value, "caption") or "").strip()
    if caption and not is_generic_raw_text(caption):
        sources.append("caption")
    if not sources:
        return "metadata"
    deduped: list[str] = []
    for source in sources:
        if source not in deduped:
            deduped.append(source)
    return "+".join(deduped)


def image_ocr_text(value: Any) -> str:
    metadata = get_value(value, "metadata") if isinstance(get_value(value, "metadata"), dict) else {}
    text = str(metadata.get("ocr_text") or get_value(value, "ocr_text") or get_value(value, "_ocr_text") or "").strip()
    return shorten_text(text, max_length=500) if text else ""


def extract_visual_description(value: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    match = re.search(r"(?:Visual|VLM caption):\s*(.*?)(?:\s+(?:Visible text|VLM asset type|Classified as|Classifier|Source page|Image size|PDF caption|Nearby text|Nearby document text):|$)", text)
    if match:
        return match.group(1).strip(" .")
    return ""


def is_aggregated_image_description(value: str) -> bool:
    text = str(value or "").strip()
    return text.startswith("Visual:") and ("Visible text:" in text or "Nearby document context:" in text)


def image_source_context(value: Any) -> str:
    metadata = get_value(value, "metadata") if isinstance(get_value(value, "metadata"), dict) else {}
    context = str(metadata.get("nearby_text") or "").strip()
    if context:
        return shorten_text(context, max_length=500)
    description = str(get_value(value, "description") or "")
    marker = "Nearby text:"
    if marker not in description:
        return ""
    _, _, remainder = description.partition(marker)
    context = remainder
    for suffix in (" Docling label:", " Source page "):
        if suffix in context:
            context = context.split(suffix, 1)[0]
    return shorten_text(context.strip(), max_length=500)


def is_generic_raw_text(text: str) -> bool:
    stripped = text.strip()
    return any(stripped.startswith(prefix) for prefix in GENERIC_RAW_PREFIXES)


def shorten_text(value: str, *, max_length: int) -> str:
    cleaned = " ".join(str(value or "").split())
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[:max_length].rsplit(" ", 1)[0].rstrip(".,;:") + "..."


def has_path(record: dict[str, Any]) -> bool:
    return bool(str(record.get("path") or ""))


def float_value(value: Any) -> float:
    return float(value) if isinstance(value, int | float) else 0.0


def int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def is_supporting_asset(record: dict[str, Any]) -> bool:
    asset_type = str(record.get("asset_type") or "").lower()
    selected_for = str(record.get("selected_for") or "").lower()
    if asset_type == "logo" or selected_for.endswith("_logo"):
        return False
    return True
