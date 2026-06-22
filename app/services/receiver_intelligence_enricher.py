from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import httpx

from app.schemas.company_intelligence import (
    AssetRecommendation,
    IntelligenceItem,
    ReceiverIntelligence,
    asset_recommendation_from_dict,
    intelligence_item_from_dict,
    now_utc,
    receiver_intelligence_json_schema,
)

LocalLlmProvider = Literal["mock", "ollama"]

DEFAULT_OLLAMA_MODEL = "qwen3.5:9b"
DEFAULT_OLLAMA_URL = "http://localhost:11434"


class LocalLlmEnrichmentError(RuntimeError):
    pass


def enrich_receiver_intelligence_from_file(
    curated_json_path: Path,
    *,
    provider: LocalLlmProvider = "mock",
    model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    max_evidence_per_section: int = 8,
    max_assets: int = 8,
    timeout: float = 180.0,
    temperature: float = 0.0,
    num_ctx: int = 32768,
) -> ReceiverIntelligence:
    curated_profile = json.loads(curated_json_path.read_text(encoding="utf-8"))
    return enrich_receiver_intelligence(
        curated_profile,
        provider=provider,
        model=model,
        ollama_url=ollama_url,
        max_evidence_per_section=max_evidence_per_section,
        max_assets=max_assets,
        timeout=timeout,
        temperature=temperature,
        num_ctx=num_ctx,
    )


def enrich_receiver_intelligence(
    curated_profile: dict[str, Any],
    *,
    provider: LocalLlmProvider = "mock",
    model: str = DEFAULT_OLLAMA_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    max_evidence_per_section: int = 8,
    max_assets: int = 8,
    timeout: float = 180.0,
    temperature: float = 0.0,
    num_ctx: int = 32768,
) -> ReceiverIntelligence:
    if curated_profile.get("role") != "receiver":
        raise ValueError("Receiver intelligence enrichment requires a curated receiver profile.")

    prompt_payload = build_receiver_prompt_payload(
        curated_profile,
        max_evidence_per_section=max_evidence_per_section,
        max_assets=max_assets,
    )
    if provider == "mock":
        raw_output = build_mock_receiver_intelligence(prompt_payload)
    elif provider == "ollama":
        prompt = build_receiver_prompt(prompt_payload)
        raw_output = call_ollama_structured_output(
            prompt,
            model=model,
            ollama_url=ollama_url,
            timeout=timeout,
            temperature=temperature,
            num_ctx=num_ctx,
        )
    else:
        raise ValueError(f"Unsupported local LLM provider: {provider}")

    return normalize_receiver_intelligence(
        raw_output,
        curated_profile=curated_profile,
        provider=provider,
        model=model,
    )


def build_receiver_prompt_payload(
    curated_profile: dict[str, Any],
    *,
    max_evidence_per_section: int,
    max_assets: int,
) -> dict[str, Any]:
    evidence_by_id = {
        str(item.get("evidence_id")): item
        for item in curated_profile.get("evidence", [])
        if isinstance(item, dict) and item.get("evidence_id")
    }
    sections: list[dict[str, Any]] = []
    for section in curated_profile.get("sections", []):
        if not isinstance(section, dict):
            continue
        selected_evidence = []
        for evidence_id in section.get("evidence_ids", [])[:max_evidence_per_section]:
            evidence = evidence_by_id.get(str(evidence_id))
            if not evidence:
                continue
            source = evidence.get("source") if isinstance(evidence.get("source"), dict) else {}
            selected_evidence.append(
                {
                    "evidence_id": evidence.get("evidence_id"),
                    "summary": evidence.get("summary"),
                    "evidence_type": evidence.get("evidence_type"),
                    "metrics": evidence.get("metrics", []),
                    "entities": evidence.get("entities", []),
                    "signal_tags": evidence.get("signal_tags", []),
                    "text": evidence.get("text"),
                    "source_pdf": source.get("source_pdf"),
                    "page": source.get("page_number"),
                    "categories": evidence.get("categories", []),
                }
            )
        sections.append(
            {
                "category": section.get("category"),
                "title": section.get("title"),
                "description": section.get("description"),
                "evidence": selected_evidence,
            }
        )

    assets = []
    for asset in curated_profile.get("visual_assets", [])[:max_assets]:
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

    return {
        "company_id": curated_profile.get("company_id"),
        "role": curated_profile.get("role"),
        "source_pdf": curated_profile.get("source_pdf"),
        "sections": sections,
        "visual_assets": assets,
    }


def build_receiver_prompt(prompt_payload: dict[str, Any]) -> str:
    return (
        "You are extracting structured receiver-company intelligence for a B2B marketing collateral generator.\n"
        "Use only the provided curated evidence. Do not invent facts. Every factual item must cite one or more provided evidence_ids.\n"
        "Prefer concise business language. Focus on what a sender could use to build a relevant B2B pitch.\n"
        "Return JSON matching the provided schema. Do not include markdown.\n\n"
        "Required interpretation:\n"
        "- business_model: one concise summary of what the receiver does.\n"
        "- core_operations: operational footprint, services, value chain, and process context.\n"
        "- operational_challenges: risks, pain points, constraints, and pressure points.\n"
        "- strategic_priorities: strategy, transformation, growth, and operational initiatives.\n"
        "- technology_signals: automation, digital, data, cyber, systems, and technology clues.\n"
        "- sustainability_context: emissions, climate, safety, ESG, and decarbonization context.\n"
        "- financial_context: revenue, EBIT, costs, margins, investment, and performance context.\n"
        "- stakeholders: customers, employees, suppliers, governance, departments, and decision groups.\n"
        "- pitch_relevance: practical angles a sender could use later; keep them grounded, not sales copy.\n"
        "- recommended_assets: choose useful assets only from provided asset_ids.\n\n"
        f"Curated receiver evidence payload:\n{json.dumps(prompt_payload, ensure_ascii=False, indent=2)}"
    )


def call_ollama_structured_output(
    prompt: str,
    *,
    model: str,
    ollama_url: str,
    timeout: float,
    temperature: float,
    num_ctx: int,
) -> dict[str, Any]:
    url = f"{ollama_url.rstrip('/')}/api/generate"
    request = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "format": receiver_intelligence_json_schema(),
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
        },
        "keep_alive": "15m",
    }
    try:
        response = httpx.post(url, json=request, timeout=timeout)
        response.raise_for_status()
    except httpx.TimeoutException as exc:
        raise LocalLlmEnrichmentError(
            f"Ollama request timed out after {timeout:.0f}s for model {model}. "
            "Use a smaller model, lower --max-evidence-per-section, lower --num-ctx, or increase --timeout."
        ) from exc
    except httpx.HTTPError as exc:
        raise LocalLlmEnrichmentError(
            f"Failed to call Ollama at {ollama_url}. Start Ollama and pull the model first, e.g. "
            f"`ollama pull {model}`."
        ) from exc

    payload = response.json()
    raw_text = str(payload.get("response") or payload.get("thinking") or "")
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        return extract_json_object(raw_text)


def extract_json_object(raw_text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
    if not match:
        raise LocalLlmEnrichmentError("Local LLM did not return a JSON object.")
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise LocalLlmEnrichmentError("Local LLM returned malformed JSON.") from exc
    if not isinstance(parsed, dict):
        raise LocalLlmEnrichmentError("Local LLM returned JSON that is not an object.")
    return parsed


def build_mock_receiver_intelligence(prompt_payload: dict[str, Any]) -> dict[str, Any]:
    section_text = {section["category"]: section.get("evidence", []) for section in prompt_payload.get("sections", [])}
    assets = prompt_payload.get("visual_assets", [])
    return {
        "business_model": mock_item(
            "Global logistics and delivery operator",
            section_text.get("overview", []),
            "The receiver can be positioned around its logistics network, delivery services, and supply-chain role.",
        ),
        "core_operations": [
            mock_item("Logistics operations and delivery network", section_text.get("operations", [])),
        ],
        "operational_challenges": [
            mock_item("Operational complexity and risk pressure", section_text.get("challenges", [])),
        ],
        "strategic_priorities": [
            mock_item("Growth and transformation priorities", section_text.get("strategy_initiatives", [])),
        ],
        "technology_signals": [
            mock_item("Digitalization, automation, and cyber signals", section_text.get("technologies", [])),
        ],
        "sustainability_context": [
            mock_item("Decarbonization and ESG context", section_text.get("sustainability", [])),
        ],
        "financial_context": [
            mock_item("Financial performance and investment context", section_text.get("financials", [])),
        ],
        "stakeholders": [
            mock_item("Customers, employees, and governance groups", section_text.get("stakeholders", [])),
        ],
        "pitch_relevance": [
            mock_item(
                "Potential B2B pitch bridge",
                (section_text.get("challenges", []) + section_text.get("technologies", []))[:4],
                "Use receiver challenges and technology signals to select sender offerings later.",
            )
        ],
        "recommended_assets": [
            {
                "asset_id": asset.get("asset_id"),
                "usage": asset.get("selected_for") or "supporting_visual",
                "reason": f"Selected curated {asset.get('asset_type')} asset for receiver context.",
            }
            for asset in assets[:3]
            if asset.get("asset_id")
        ],
        "source_evidence_ids": sorted(
            {
                evidence.get("evidence_id")
                for evidence_list in section_text.values()
                for evidence in evidence_list[:2]
                if evidence.get("evidence_id")
            }
        ),
        "warnings": ["Mock provider output. Use provider=ollama for real local LLM enrichment."],
    }


def mock_item(title: str, evidence: list[dict[str, Any]], marketing_relevance: str = "") -> dict[str, Any]:
    selected = evidence[:3]
    summary = " ".join(str(item.get("text") or "") for item in selected)
    if not summary:
        summary = "No evidence was available for this section."
    return {
        "title": title,
        "summary": truncate_text(summary, max_length=700),
        "evidence_ids": [str(item.get("evidence_id")) for item in selected if item.get("evidence_id")],
        "marketing_relevance": marketing_relevance or "Useful as grounded receiver context for later pitch generation.",
    }


def normalize_receiver_intelligence(
    raw_output: dict[str, Any],
    *,
    curated_profile: dict[str, Any],
    provider: str,
    model: str,
) -> ReceiverIntelligence:
    valid_evidence_ids = {
        str(item.get("evidence_id"))
        for item in curated_profile.get("evidence", [])
        if isinstance(item, dict) and item.get("evidence_id")
    }
    valid_asset_ids = {
        str(item.get("asset_id"))
        for item in curated_profile.get("visual_assets", [])
        if isinstance(item, dict) and item.get("asset_id")
    }
    warnings = [str(item) for item in raw_output.get("warnings", []) if isinstance(item, str)]

    def normalize_item(value: Any, fallback_title: str) -> IntelligenceItem:
        item = intelligence_item_from_dict(value if isinstance(value, dict) else {})
        evidence_ids, removed = filter_valid_ids(item.evidence_ids, valid_evidence_ids)
        if removed:
            warnings.append(f"Removed invalid evidence ids from {fallback_title}: {', '.join(removed)}")
        return IntelligenceItem(
            title=item.title or fallback_title,
            summary=item.summary or "No summary generated.",
            evidence_ids=evidence_ids,
            marketing_relevance=item.marketing_relevance,
        )

    def normalize_items(field: str, fallback_title: str) -> tuple[IntelligenceItem, ...]:
        values = raw_output.get(field)
        if not isinstance(values, list):
            warnings.append(f"Field {field} was missing or not a list.")
            return ()
        normalized = tuple(normalize_item(value, fallback_title) for value in values[:8])
        return tuple(item for item in normalized if item.summary)

    recommended_assets = []
    for raw_asset in raw_output.get("recommended_assets", []):
        if not isinstance(raw_asset, dict):
            continue
        asset = asset_recommendation_from_dict(raw_asset)
        if asset.asset_id not in valid_asset_ids:
            warnings.append(f"Removed invalid asset id: {asset.asset_id}")
            continue
        recommended_assets.append(asset)

    source_evidence_ids, removed_source_ids = filter_valid_ids(
        tuple(str(item) for item in raw_output.get("source_evidence_ids", []) if isinstance(item, str)),
        valid_evidence_ids,
    )
    if removed_source_ids:
        warnings.append(f"Removed invalid source evidence ids: {', '.join(removed_source_ids)}")

    all_item_evidence_ids = sorted(
        {
            evidence_id
            for item in [
                normalize_item(raw_output.get("business_model"), "Business model"),
                *normalize_items("core_operations", "Core operation"),
                *normalize_items("operational_challenges", "Operational challenge"),
                *normalize_items("strategic_priorities", "Strategic priority"),
                *normalize_items("technology_signals", "Technology signal"),
                *normalize_items("sustainability_context", "Sustainability context"),
                *normalize_items("financial_context", "Financial context"),
                *normalize_items("stakeholders", "Stakeholder context"),
                *normalize_items("pitch_relevance", "Pitch relevance"),
            ]
            for evidence_id in item.evidence_ids
        }
    )
    merged_source_ids = tuple(sorted(set(source_evidence_ids).union(all_item_evidence_ids)))

    return ReceiverIntelligence(
        company_id=str(curated_profile.get("company_id") or ""),
        source_pdf=str(curated_profile.get("source_pdf") or ""),
        generated_at=now_utc(),
        provider=provider,
        model=model,
        business_model=normalize_item(raw_output.get("business_model"), "Business model"),
        core_operations=normalize_items("core_operations", "Core operation"),
        operational_challenges=normalize_items("operational_challenges", "Operational challenge"),
        strategic_priorities=normalize_items("strategic_priorities", "Strategic priority"),
        technology_signals=normalize_items("technology_signals", "Technology signal"),
        sustainability_context=normalize_items("sustainability_context", "Sustainability context"),
        financial_context=normalize_items("financial_context", "Financial context"),
        stakeholders=normalize_items("stakeholders", "Stakeholder context"),
        pitch_relevance=normalize_items("pitch_relevance", "Pitch relevance"),
        recommended_assets=tuple(recommended_assets[:8]),
        source_evidence_ids=merged_source_ids,
        warnings=tuple(dict.fromkeys(warnings)),
    )


def filter_valid_ids(ids: tuple[str, ...], valid_ids: set[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    kept = tuple(item for item in ids if item in valid_ids)
    removed = tuple(item for item in ids if item and item not in valid_ids)
    return kept, removed


def truncate_text(value: str, *, max_length: int) -> str:
    cleaned = re.sub(r"\s+", " ", value).strip()
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[:max_length].rsplit(" ", 1)[0] + "..."


def receiver_intelligence_to_markdown(intelligence: ReceiverIntelligence) -> str:
    lines = [
        f"# Receiver Intelligence: {intelligence.company_id}",
        "",
        f"- Source PDF: {intelligence.source_pdf}",
        f"- Provider: {intelligence.provider}",
        f"- Model: {intelligence.model}",
        f"- Evidence refs: {len(intelligence.source_evidence_ids)}",
        "",
    ]
    if intelligence.warnings:
        lines.append("## Warnings")
        lines.extend(f"- {warning}" for warning in intelligence.warnings)
        lines.append("")

    lines.extend(render_item("Business Model", intelligence.business_model))
    for title, items in (
        ("Core Operations", intelligence.core_operations),
        ("Operational Challenges", intelligence.operational_challenges),
        ("Strategic Priorities", intelligence.strategic_priorities),
        ("Technology Signals", intelligence.technology_signals),
        ("Sustainability Context", intelligence.sustainability_context),
        ("Financial Context", intelligence.financial_context),
        ("Stakeholders", intelligence.stakeholders),
        ("Pitch Relevance", intelligence.pitch_relevance),
    ):
        lines.append(f"## {title}")
        if not items:
            lines.append("- No items generated.")
            lines.append("")
            continue
        for item in items:
            lines.extend(render_item_block(item))
        lines.append("")

    lines.append("## Recommended Assets")
    if not intelligence.recommended_assets:
        lines.append("- No assets recommended.")
    for asset in intelligence.recommended_assets:
        lines.append(f"- {asset.asset_id}: {asset.usage} - {asset.reason}")
    lines.append("")
    return "\n".join(lines)


def render_item(title: str, item: IntelligenceItem) -> list[str]:
    return [f"## {title}", *render_item_block(item), ""]


def render_item_block(item: IntelligenceItem) -> list[str]:
    evidence = ", ".join(item.evidence_ids) if item.evidence_ids else "none"
    lines = [
        f"### {item.title}",
        item.summary,
        f"Evidence: {evidence}",
    ]
    if item.marketing_relevance:
        lines.append(f"Marketing relevance: {item.marketing_relevance}")
    return lines


def write_receiver_intelligence(intelligence: ReceiverIntelligence, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{intelligence.company_id}_receiver_intelligence"
    json_path = output_dir / f"{stem}.json"
    markdown_path = output_dir / f"{stem}.md"
    json_path.write_text(json.dumps(intelligence.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    markdown_path.write_text(receiver_intelligence_to_markdown(intelligence), encoding="utf-8")
    return json_path, markdown_path
