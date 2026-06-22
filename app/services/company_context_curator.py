from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.schemas.company_profile import (
    CuratedCompanyProfile,
    CuratedEvidence,
    CuratedSection,
    CuratedVisualAsset,
    now_utc,
)
from app.schemas.pdf_context import CompanyRole, SourceReference


SECTION_DESCRIPTIONS: dict[CompanyRole, dict[str, str]] = {
    "sender": {
        "overview": "Extracted company positioning and high-level context.",
        "offerings": "Products, services, platforms, and capabilities the sender can pitch.",
        "use_cases": "Concrete business scenarios, workflows, and application areas.",
        "value_propositions": "Business outcomes, efficiency gains, and measurable value claims.",
        "technologies": "Technical capabilities, AI/data/cloud/integration signals, and architecture cues.",
        "proof_points": "Evidence, customer references, examples, benchmarks, and market facts.",
        "governance": "Trust, compliance, security, privacy, and responsible AI claims.",
    },
    "receiver": {
        "overview": "Extracted company positioning, business model, and market context.",
        "operations": "Operational footprint, services, value chain, and process context.",
        "challenges": "Risks, constraints, pain points, regulatory issues, and operational pressure.",
        "strategy_initiatives": "Strategic priorities, transformation programs, and growth initiatives.",
        "technologies": "Technology, automation, digitalization, data, cyber, and IT signals.",
        "sustainability": "Climate, emissions, decarbonization, safety, and ESG context.",
        "financials": "Financial indicators, growth, margin, revenue, costs, and performance context.",
        "stakeholders": "Customers, employees, suppliers, boards, departments, and governance context.",
    },
}

SECTION_KEYWORDS: dict[CompanyRole, dict[str, tuple[str, ...]]] = {
    "sender": {
        "overview": ("about", "company", "business ai", "portfolio", "value", "strategy", "sap"),
        "offerings": (
            "solution",
            "solutions",
            "product",
            "products",
            "platform",
            "service",
            "services",
            "portfolio",
            "suite",
            "cloud",
            "successfactors",
            "transportation management",
            "joule",
            "copilot",
        ),
        "use_cases": (
            "use case",
            "scenario",
            "workflow",
            "processing",
            "replenishment",
            "forecast",
            "delivery note",
            "goods receipt",
            "invoice",
            "lead scoring",
            "recommendations",
        ),
        "value_propositions": (
            "save",
            "savings",
            "increase",
            "reduce",
            "improve",
            "benefit",
            "value",
            "performance",
            "productivity",
            "efficiency",
            "automated",
            "automation",
        ),
        "technologies": (
            "ai",
            "generative",
            "machine learning",
            "foundation model",
            "data",
            "cloud",
            "api",
            "integration",
            "analytics",
            "model",
        ),
        "proof_points": (
            "customer",
            "customers",
            "case",
            "benchmark",
            "source",
            "%",
            "$",
            "trillion",
            "example",
            "results",
        ),
        "governance": (
            "privacy",
            "security",
            "responsible",
            "reliable",
            "compliant",
            "trusted",
            "control",
            "governance",
            "ethics",
        ),
    },
    "receiver": {
        "overview": (
            "global",
            "logistics",
            "group",
            "business model",
            "value chain",
            "division",
            "services",
            "mail",
            "parcel",
            "express",
            "supply chain",
        ),
        "operations": (
            "operations",
            "transport",
            "warehouse",
            "warehouses",
            "delivery",
            "network",
            "freight",
            "fleet",
            "shipment",
            "fulfillment",
            "logistics",
        ),
        "challenges": (
            "challenge",
            "risk",
            "risks",
            "complex",
            "labor",
            "cost",
            "delay",
            "accident",
            "emissions",
            "inflation",
            "regulation",
            "demographic",
            "volatility",
            "cyber",
            "shortage",
            "pressure",
        ),
        "strategy_initiatives": (
            "strategy",
            "2030",
            "digital",
            "automation",
            "growth",
            "investment",
            "initiative",
            "focus",
            "transformation",
            "program",
        ),
        "technologies": (
            "technology",
            "technological",
            "digital",
            "automation",
            "automated",
            "data",
            "ai",
            "it",
            "cyber",
            "platform",
            "system",
        ),
        "sustainability": (
            "sustainability",
            "emissions",
            "greenhouse",
            "decarbonization",
            "climate",
            "ghg",
            "co2",
            "environment",
            "safety",
            "accident",
        ),
        "financials": (
            "revenue",
            "ebit",
            "cash flow",
            "profit",
            "margin",
            "billion",
            "financial",
            "cost",
            "growth",
            "earnings",
        ),
        "stakeholders": (
            "employees",
            "employee",
            "customer",
            "customers",
            "supplier",
            "suppliers",
            "board",
            "committee",
            "department",
            "stakeholder",
        ),
    },
}

BOILERPLATE_PATTERNS = (
    re.compile(r"^(public|external|confidential)$", re.IGNORECASE),
    re.compile(r"^\d+$"),
    re.compile(r"^© .*all rights reserved", re.IGNORECASE),
    re.compile(r"all rights reserved", re.IGNORECASE),
    re.compile(r"^combined management report consolidated financial statements further information", re.IGNORECASE),
)

ASSET_BASE_SCORES = {
    "logo": 9.0,
    "product_screenshot": 8.0,
    "chart_or_diagram": 7.0,
    "table_image": 6.5,
    "people_photo": 5.0,
    "visual_asset": 4.0,
    "raw_extracted_image": 3.0,
    "decorative_visual": 2.0,
    "icon": 1.5,
}

METRIC_PATTERN = re.compile(
    r"(?:[$€£]\s?\d+(?:[.,]\d+)?\s?(?:bn|billion|m|million|trillion)?)|"
    r"(?:\b\d+(?:[.,]\d+)?\s?(?:%|percent|percentage points|bn|billion|m|million|trillion|"
    r"employees|countries|markets|sites|warehouses|vehicles|shipments|parcels|tons|tonnes|co2|years?)\b)",
    re.IGNORECASE,
)

YEAR_PATTERN = re.compile(r"\b20\d{2}\b")

ENTITY_PATTERN = re.compile(
    r"\b(?:[A-Z][A-Za-z0-9&.+-]*(?:\s+[A-Z][A-Za-z0-9&.+-]*){0,4}|[A-Z]{2,}(?:\s+[A-Z0-9]{2,}){0,3})\b"
)

SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?])\s+")

SIGNAL_TAG_KEYWORDS: dict[str, tuple[str, ...]] = {
    "capability": (
        "solution",
        "platform",
        "service",
        "automate",
        "automation",
        "enable",
        "supports",
        "optimize",
        "integrate",
        "workflow",
    ),
    "pain_point": (
        "risk",
        "challenge",
        "shortage",
        "pressure",
        "delay",
        "cost",
        "complex",
        "volatility",
        "manual",
        "constraint",
    ),
    "technology": (
        "ai",
        "machine learning",
        "generative",
        "data",
        "cloud",
        "analytics",
        "digital",
        "api",
        "cyber",
        "automation",
    ),
    "outcome": (
        "reduce",
        "increase",
        "improve",
        "save",
        "efficiency",
        "productivity",
        "growth",
        "performance",
        "margin",
    ),
    "strategy": (
        "strategy",
        "initiative",
        "program",
        "investment",
        "focus",
        "transformation",
        "2030",
        "target",
    ),
    "governance": (
        "security",
        "privacy",
        "compliance",
        "responsible",
        "governance",
        "trust",
        "ethical",
    ),
    "sustainability": (
        "emissions",
        "climate",
        "sustainability",
        "carbon",
        "co2",
        "decarbonization",
        "greenhouse",
    ),
    "financial": (
        "revenue",
        "ebit",
        "profit",
        "cash flow",
        "margin",
        "earnings",
        "billion",
        "million",
    ),
    "operations": (
        "network",
        "transport",
        "warehouse",
        "delivery",
        "fleet",
        "shipment",
        "logistics",
        "supply chain",
    ),
}

GENERIC_ENTITY_WORDS = {
    "AI",
    "API",
    "CO2",
    "ESG",
    "PDF",
    "The",
    "This",
    "These",
    "Those",
    "It",
    "We",
    "Our",
}


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    chunk: dict[str, Any]
    text: str
    categories: tuple[str, ...]
    matched_terms: tuple[str, ...]
    matched_terms_by_category: dict[str, tuple[str, ...]]
    category_scores: dict[str, float]
    score: float
    evidence_signals: dict[str, Any]


def curate_company_context_from_file(
    parsed_json_path: Path,
    *,
    max_evidence_per_section: int = 20,
    max_assets: int = 24,
) -> CuratedCompanyProfile:
    parsed_document = json.loads(parsed_json_path.read_text(encoding="utf-8"))
    return curate_company_context(
        parsed_document,
        max_evidence_per_section=max_evidence_per_section,
        max_assets=max_assets,
    )


def curate_company_context(
    parsed_document: dict[str, Any],
    *,
    max_evidence_per_section: int = 20,
    max_assets: int = 24,
) -> CuratedCompanyProfile:
    company_id = str(parsed_document.get("company_id") or "unknown")
    role = parse_role(parsed_document.get("role"))
    source_pdf = str(parsed_document.get("source_pdf") or "")
    chunks = tuple(chunk for chunk in parsed_document.get("chunks", []) if isinstance(chunk, dict))
    images = tuple(image for image in parsed_document.get("images", []) if isinstance(image, dict))

    scored_chunks = score_chunks(chunks, role=role)
    evidence_by_category = select_evidence_by_category(
        scored_chunks,
        role=role,
        max_evidence_per_section=max_evidence_per_section,
    )
    evidence = build_evidence_records(
        evidence_by_category=evidence_by_category,
        company_id=company_id,
        role=role,
    )
    sections = build_sections(
        evidence_by_category=evidence_by_category,
        evidence_records=evidence,
        role=role,
    )
    assets = curate_visual_assets(
        images,
        company_id=company_id,
        role=role,
        max_assets=max_assets,
    )
    warnings = build_warnings(
        chunks=chunks,
        images=images,
        evidence=evidence,
        assets=assets,
    )

    return CuratedCompanyProfile(
        company_id=company_id,
        role=role,
        source_pdf=source_pdf,
        curated_at=now_utc(),
        input_stats={"chunks": len(chunks), "images": len(images)},
        sections=sections,
        visual_assets=assets,
        evidence=evidence,
        warnings=warnings,
        curation_metadata={
            "version": "v2",
            "strategy": "deterministic_structured_extraction",
            "llm_used": False,
            "selected_chunks": len(scored_chunks),
            "selected_evidence": len(evidence),
        },
    )


def parse_role(value: Any) -> CompanyRole:
    if value in {"sender", "receiver"}:
        return value
    raise ValueError(f"Unsupported company role in parsed document: {value!r}")


def score_chunks(chunks: tuple[dict[str, Any], ...], *, role: CompanyRole) -> tuple[ScoredChunk, ...]:
    scored: list[ScoredChunk] = []
    seen_text: set[str] = set()
    for chunk in chunks:
        raw_text = str(chunk.get("text") or "")
        text = clean_evidence_text(raw_text)
        if not is_meaningful_text(text):
            continue
        fingerprint = text_fingerprint(text)
        if fingerprint in seen_text:
            continue
        seen_text.add(fingerprint)

        evidence_signals = extract_evidence_signals(text, role=role)
        categories, matched_terms_by_category = classify_text(
            text,
            chunk=chunk,
            role=role,
            signal_tags=tuple(evidence_signals.get("signal_tags", ())),
        )
        if not categories:
            continue
        category_scores = {
            category: score_text(text=text, chunk=chunk, matched_terms=matched_terms, evidence_signals=evidence_signals)
            for category, matched_terms in matched_terms_by_category.items()
        }
        matched_terms = tuple(sorted({term for terms in matched_terms_by_category.values() for term in terms}))
        score = max(category_scores.values()) if category_scores else 0.0
        scored.append(
            ScoredChunk(
                chunk=chunk,
                text=text,
                categories=categories,
                matched_terms=matched_terms,
                matched_terms_by_category=matched_terms_by_category,
                category_scores=category_scores,
                score=score,
                evidence_signals=evidence_signals,
            )
        )
    return tuple(sorted(scored, key=lambda item: item.score, reverse=True))


def classify_text(
    text: str,
    *,
    chunk: dict[str, Any],
    role: CompanyRole,
    signal_tags: tuple[str, ...] = (),
) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
    haystack = " ".join(
        (
            text,
            " ".join(str(value) for value in chunk.get("section_path", []) if isinstance(value, str)),
            str(chunk.get("kind") or ""),
        )
    ).lower()
    categories: list[str] = []
    matched_terms_by_category: dict[str, tuple[str, ...]] = {}
    for category, keywords in SECTION_KEYWORDS[role].items():
        category_matches = [keyword for keyword in keywords if keyword in haystack]
        if category_matches:
            categories.append(category)
            matched_terms_by_category[category] = tuple(sorted(set(category_matches)))
    inferred = infer_categories_from_signal_tags(role=role, signal_tags=signal_tags)
    for category, terms in inferred.items():
        if category not in categories:
            categories.append(category)
            matched_terms_by_category[category] = tuple(sorted(terms))
    return tuple(categories), matched_terms_by_category


def score_text(
    *,
    text: str,
    chunk: dict[str, Any],
    matched_terms: tuple[str, ...],
    evidence_signals: dict[str, Any] | None = None,
) -> float:
    evidence_signals = evidence_signals or {}
    score = float(len(matched_terms) * 3)
    kind = str(chunk.get("kind") or "")
    if kind == "heading":
        score += 4
    if kind == "list":
        score += 1
    if any(char.isdigit() for char in text):
        score += 1.5
    metrics = evidence_signals.get("metrics", ())
    if isinstance(metrics, tuple | list):
        score += min(len(metrics), 3) * 1.5
    signal_tags = evidence_signals.get("signal_tags", ())
    if isinstance(signal_tags, tuple | list):
        score += min(len(signal_tags), 4) * 0.75
    claim_sentences = evidence_signals.get("claim_sentences", ())
    if isinstance(claim_sentences, tuple | list) and claim_sentences:
        score += 1.0
    length = len(text)
    if 120 <= length <= 700:
        score += 3
    elif 60 <= length < 120:
        score += 1.5
    elif length > 1200:
        score -= 3
    return round(score, 3)


def extract_evidence_signals(text: str, *, role: CompanyRole) -> dict[str, Any]:
    sentences = split_sentences(text)
    metrics = extract_metrics(text)
    entities = extract_entities(text)
    signal_tags = extract_signal_tags(text)
    claim_sentences = select_claim_sentences(sentences, metrics=metrics, signal_tags=signal_tags)
    evidence_type = infer_evidence_type(signal_tags=signal_tags, metrics=metrics, role=role)
    return {
        "summary": make_evidence_summary(text, sentences=sentences, claim_sentences=claim_sentences),
        "evidence_type": evidence_type,
        "metrics": metrics,
        "entities": entities,
        "signal_tags": signal_tags,
        "claim_sentences": claim_sentences,
    }


def split_sentences(text: str) -> tuple[str, ...]:
    parts = [clean_evidence_text(part) for part in SENTENCE_SPLIT_PATTERN.split(text)]
    return tuple(part for part in parts if part)


def extract_metrics(text: str) -> tuple[str, ...]:
    values = [clean_evidence_text(match.group(0)) for match in METRIC_PATTERN.finditer(text)]
    values.extend(match.group(0) for match in YEAR_PATTERN.finditer(text))
    return tuple(dedupe_preserve_order(value for value in values if value))


def extract_entities(text: str, *, limit: int = 12) -> tuple[str, ...]:
    entities: list[str] = []
    for match in ENTITY_PATTERN.finditer(text):
        value = clean_evidence_text(match.group(0)).strip(".,:;()[]")
        if not value or value in GENERIC_ENTITY_WORDS:
            continue
        if value.lower() in {"source", "page", "public", "external"}:
            continue
        if len(value) < 3:
            continue
        entities.append(value)
    return tuple(dedupe_preserve_order(entities)[:limit])


def extract_signal_tags(text: str) -> tuple[str, ...]:
    haystack = text.lower()
    tags: list[str] = []
    for tag, keywords in SIGNAL_TAG_KEYWORDS.items():
        if any(keyword in haystack for keyword in keywords):
            tags.append(tag)
    if extract_metrics(text):
        tags.append("metric")
    return tuple(dedupe_preserve_order(tags))


def select_claim_sentences(
    sentences: tuple[str, ...],
    *,
    metrics: tuple[str, ...],
    signal_tags: tuple[str, ...],
    limit: int = 3,
) -> tuple[str, ...]:
    selected: list[str] = []
    metric_terms = tuple(metric.lower() for metric in metrics)
    for sentence in sentences:
        lowered = sentence.lower()
        if any(metric.lower() in lowered for metric in metric_terms):
            selected.append(sentence)
            continue
        if any(keyword in lowered for tag in signal_tags for keyword in SIGNAL_TAG_KEYWORDS.get(tag, ())):
            selected.append(sentence)
    return tuple(dedupe_preserve_order(selected)[:limit])


def infer_evidence_type(*, signal_tags: tuple[str, ...], metrics: tuple[str, ...], role: CompanyRole) -> str:
    ordered = (
        "pain_point",
        "capability",
        "technology",
        "outcome",
        "strategy",
        "operations",
        "financial",
        "sustainability",
        "governance",
    )
    for tag in ordered:
        if tag in signal_tags:
            return tag
    if metrics:
        return "metric"
    return "sender_context" if role == "sender" else "receiver_context"


def infer_categories_from_signal_tags(*, role: CompanyRole, signal_tags: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    tags = set(signal_tags)
    inferred: dict[str, tuple[str, ...]] = {}
    if role == "sender":
        if "capability" in tags:
            inferred["offerings"] = ("signal:capability",)
        if "technology" in tags:
            inferred["technologies"] = ("signal:technology",)
        if "outcome" in tags:
            inferred["value_propositions"] = ("signal:outcome",)
        if "governance" in tags:
            inferred["governance"] = ("signal:governance",)
        if "metric" in tags or "financial" in tags:
            inferred["proof_points"] = ("signal:metric",)
    else:
        if "pain_point" in tags:
            inferred["challenges"] = ("signal:pain_point",)
        if "operations" in tags:
            inferred["operations"] = ("signal:operations",)
        if "strategy" in tags:
            inferred["strategy_initiatives"] = ("signal:strategy",)
        if "technology" in tags:
            inferred["technologies"] = ("signal:technology",)
        if "sustainability" in tags:
            inferred["sustainability"] = ("signal:sustainability",)
        if "financial" in tags or "metric" in tags:
            inferred["financials"] = ("signal:metric",)
    return inferred


def make_evidence_summary(
    text: str,
    *,
    sentences: tuple[str, ...],
    claim_sentences: tuple[str, ...],
    max_length: int = 240,
) -> str:
    candidate = claim_sentences[0] if claim_sentences else (sentences[0] if sentences else text)
    return make_highlight(candidate, max_length=max_length)


def dedupe_preserve_order(values: Any) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for value in values:
        text = str(value).strip()
        key = text.lower()
        if not text or key in seen:
            continue
        seen.add(key)
        deduped.append(text)
    return deduped


def select_evidence_by_category(
    scored_chunks: tuple[ScoredChunk, ...],
    *,
    role: CompanyRole,
    max_evidence_per_section: int,
) -> dict[str, tuple[ScoredChunk, ...]]:
    selected: dict[str, tuple[ScoredChunk, ...]] = {}
    for category in SECTION_DESCRIPTIONS[role]:
        category_hits = [chunk for chunk in scored_chunks if category in chunk.categories]
        selected[category] = tuple(
            sorted(category_hits, key=lambda item: item.category_scores.get(category, 0.0), reverse=True)[
                :max_evidence_per_section
            ]
        )
    return selected


def build_evidence_records(
    *,
    evidence_by_category: dict[str, tuple[ScoredChunk, ...]],
    company_id: str,
    role: CompanyRole,
) -> tuple[CuratedEvidence, ...]:
    by_chunk_id: dict[str, tuple[ScoredChunk, set[str], set[str], float]] = {}
    for category, scored_chunks in evidence_by_category.items():
        for scored_chunk in scored_chunks:
            chunk_id = str(scored_chunk.chunk.get("chunk_id") or text_fingerprint(scored_chunk.text))
            if chunk_id not in by_chunk_id:
                by_chunk_id[chunk_id] = (scored_chunk, set(), set(), 0.0)
            by_chunk_id[chunk_id][1].add(category)
            by_chunk_id[chunk_id][2].update(scored_chunk.matched_terms_by_category.get(category, ()))
            current_score = by_chunk_id[chunk_id][3]
            by_chunk_id[chunk_id] = (
                by_chunk_id[chunk_id][0],
                by_chunk_id[chunk_id][1],
                by_chunk_id[chunk_id][2],
                max(current_score, scored_chunk.category_scores.get(category, 0.0)),
            )

    records: list[CuratedEvidence] = []
    ordered_items = sorted(by_chunk_id.items(), key=lambda item: item[1][3], reverse=True)
    for index, (chunk_id, (scored_chunk, categories, matched_terms, score)) in enumerate(ordered_items, start=1):
        records.append(
            CuratedEvidence(
                evidence_id=f"evidence_{index:05d}",
                chunk_id=chunk_id,
                company_id=company_id,
                role=role,
                text=scored_chunk.text,
                source=source_reference_from_dict(scored_chunk.chunk.get("source")),
                kind=str(scored_chunk.chunk.get("kind") or "unknown"),
                section_path=tuple(str(value) for value in scored_chunk.chunk.get("section_path", []) if isinstance(value, str)),
                categories=tuple(sorted(categories)),
                matched_terms=tuple(sorted(matched_terms)),
                score=round(score, 3),
                summary=str(scored_chunk.evidence_signals.get("summary") or ""),
                evidence_type=str(scored_chunk.evidence_signals.get("evidence_type") or "general"),
                metrics=tuple(str(item) for item in scored_chunk.evidence_signals.get("metrics", ()) if isinstance(item, str)),
                entities=tuple(str(item) for item in scored_chunk.evidence_signals.get("entities", ()) if isinstance(item, str)),
                signal_tags=tuple(str(item) for item in scored_chunk.evidence_signals.get("signal_tags", ()) if isinstance(item, str)),
                metadata={
                    "claim_sentences": list(scored_chunk.evidence_signals.get("claim_sentences", ())),
                    "category_scores": scored_chunk.category_scores,
                    "matched_terms_by_category": scored_chunk.matched_terms_by_category,
                    "curation_method": "deterministic_structured_extraction",
                },
            )
        )
    return tuple(records)


def build_sections(
    *,
    evidence_by_category: dict[str, tuple[ScoredChunk, ...]],
    evidence_records: tuple[CuratedEvidence, ...],
    role: CompanyRole,
) -> tuple[CuratedSection, ...]:
    evidence_id_by_chunk_id = {record.chunk_id: record.evidence_id for record in evidence_records}
    sections: list[CuratedSection] = []
    for category, description in SECTION_DESCRIPTIONS[role].items():
        scored_chunks = evidence_by_category.get(category, ())
        evidence_ids = tuple(
            evidence_id_by_chunk_id[str(scored_chunk.chunk.get("chunk_id") or text_fingerprint(scored_chunk.text))]
            for scored_chunk in scored_chunks
            if str(scored_chunk.chunk.get("chunk_id") or text_fingerprint(scored_chunk.text)) in evidence_id_by_chunk_id
        )
        highlights = tuple(make_highlight(scored_chunk.text) for scored_chunk in scored_chunks[:5])
        sections.append(
            CuratedSection(
                section_id=f"{role}_{category}",
                title=title_from_category(category),
                category=category,
                role=role,
                description=description,
                evidence_ids=evidence_ids,
                highlights=highlights,
            )
        )
    return tuple(sections)


def curate_visual_assets(
    images: tuple[dict[str, Any], ...],
    *,
    company_id: str,
    role: CompanyRole,
    max_assets: int,
) -> tuple[CuratedVisualAsset, ...]:
    scored_assets: list[tuple[float, dict[str, Any]]] = []
    seen: set[str] = set()
    for image in images:
        path = image.get("path")
        caption = clean_asset_text(str(image.get("vlm_caption") or image.get("caption") or ""))
        description = clean_asset_text(str(image.get("description") or ""))
        asset_type = str(image.get("asset_type") or "raw_extracted_image")
        fingerprint = asset_fingerprint(asset_type=asset_type, caption=caption, description=description, path=path)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        score = score_asset(image, caption=caption, description=description)
        if score <= 0:
            continue
        enriched = dict(image)
        enriched["_curated_caption"] = caption
        enriched["_curated_description"] = description
        scored_assets.append((score, enriched))

    selected = sorted(scored_assets, key=lambda item: item[0], reverse=True)[:max_assets]
    assets: list[CuratedVisualAsset] = []
    for index, (score, image) in enumerate(selected, start=1):
        asset_type = str(image.get("asset_type") or "raw_extracted_image")
        assets.append(
            CuratedVisualAsset(
                asset_id=f"asset_{index:05d}",
                image_id=str(image.get("image_id") or f"image_{index:05d}"),
                company_id=company_id,
                role=role,
                asset_type=asset_type,
                selected_for=selected_for_asset(role=role, asset_type=asset_type),
                path=Path(str(image["path"])) if image.get("path") else None,
                caption=str(image.get("_curated_caption") or ""),
                description=str(image.get("_curated_description") or ""),
                source=source_reference_from_dict(image.get("source")),
                score=round(score, 3),
                classification_source=str(image.get("classification_source") or "unknown"),
                metadata=curated_asset_metadata(image),
            )
        )
    return tuple(assets)


def score_asset(image: dict[str, Any], *, caption: str, description: str) -> float:
    asset_type = str(image.get("asset_type") or "raw_extracted_image")
    score = ASSET_BASE_SCORES.get(asset_type, 2.0)
    metadata = image.get("metadata") if isinstance(image.get("metadata"), dict) else {}
    classifier_score = metadata.get("vlm_classifier_score")
    if isinstance(classifier_score, int | float):
        score += float(classifier_score) * 4
    if image.get("path"):
        score += 2
    if caption:
        score += 1
    if description:
        score += 0.5
    width = image.get("width")
    height = image.get("height")
    if isinstance(width, int) and isinstance(height, int):
        if width < 32 or height < 32:
            score -= 3
        elif width >= 120 and height >= 40:
            score += 1
    return score


def selected_for_asset(*, role: CompanyRole, asset_type: str) -> str:
    if asset_type == "logo":
        return f"{role}_logo"
    if asset_type == "product_screenshot":
        return "sender_product_visual" if role == "sender" else "receiver_technology_visual"
    if asset_type == "chart_or_diagram":
        return "supporting_chart"
    if asset_type == "table_image":
        return "supporting_data_table"
    if asset_type == "people_photo":
        return "people_or_team_visual"
    return "supporting_visual"


def curated_asset_metadata(image: dict[str, Any]) -> dict[str, Any]:
    metadata = dict(image.get("metadata") or {}) if isinstance(image.get("metadata"), dict) else {}
    for key in ("width", "height", "classification_source"):
        value = image.get(key)
        if value is not None:
            metadata[key] = value
    return metadata


def build_warnings(
    *,
    chunks: tuple[dict[str, Any], ...],
    images: tuple[dict[str, Any], ...],
    evidence: tuple[CuratedEvidence, ...],
    assets: tuple[CuratedVisualAsset, ...],
) -> tuple[str, ...]:
    warnings: list[str] = []
    if not chunks:
        warnings.append("Parsed document has no text chunks.")
    if not evidence:
        warnings.append("No role-specific evidence was selected.")
    if images and not assets:
        warnings.append("Parsed document has images, but none passed curation.")
    if not images:
        warnings.append("Parsed document has no image records.")
    return tuple(warnings)


def source_reference_from_dict(value: Any) -> SourceReference:
    if not isinstance(value, dict):
        return SourceReference(source_pdf="")
    bbox = value.get("bbox")
    parsed_bbox = tuple(float(item) for item in bbox) if isinstance(bbox, list | tuple) and len(bbox) == 4 else None
    page_number = value.get("page_number")
    return SourceReference(
        source_pdf=str(value.get("source_pdf") or ""),
        page_number=page_number if isinstance(page_number, int) else None,
        bbox=parsed_bbox,
    )


def clean_evidence_text(value: str) -> str:
    text = value.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    return text


def clean_asset_text(value: str) -> str:
    text = clean_evidence_text(value)
    words = text.split()
    cleaned_words: list[str] = []
    last_word = ""
    repeat_count = 0
    for word in words:
        normalized = re.sub(r"[^a-z0-9]", "", word.lower())
        if normalized and normalized == last_word:
            repeat_count += 1
            if repeat_count <= 2:
                cleaned_words.append(word)
        else:
            last_word = normalized
            repeat_count = 1
            cleaned_words.append(word)
    return " ".join(cleaned_words)


def is_meaningful_text(text: str) -> bool:
    if len(text) < 35:
        return False
    for pattern in BOILERPLATE_PATTERNS:
        if pattern.search(text):
            return False
    alpha_count = sum(1 for char in text if char.isalpha())
    return alpha_count / max(len(text), 1) > 0.35


def text_fingerprint(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()[:220]


def asset_fingerprint(*, asset_type: str, caption: str, description: str, path: Any) -> str:
    source = caption or description or str(path or "")
    return f"{asset_type}:{text_fingerprint(source)}"


def make_highlight(text: str, *, max_length: int = 260) -> str:
    if len(text) <= max_length:
        return text
    truncated = text[:max_length].rsplit(" ", 1)[0]
    return f"{truncated}..."


def title_from_category(category: str) -> str:
    return category.replace("_", " ").title()


def profile_to_markdown(profile: CuratedCompanyProfile) -> str:
    lines = [
        f"# Curated {profile.role.title()} Profile: {profile.company_id}",
        "",
        f"- Source PDF: {profile.source_pdf}",
        f"- Input chunks: {profile.input_stats.get('chunks', 0)}",
        f"- Input images: {profile.input_stats.get('images', 0)}",
        f"- Selected evidence records: {len(profile.evidence)}",
        f"- Selected visual assets: {len(profile.visual_assets)}",
        f"- Curator: {profile.curator_name}",
        "",
    ]
    if profile.warnings:
        lines.append("## Warnings")
        lines.extend(f"- {warning}" for warning in profile.warnings)
        lines.append("")

    evidence_by_id = {evidence.evidence_id: evidence for evidence in profile.evidence}
    lines.append("## Sections")
    for section in profile.sections:
        lines.append(f"### {section.title}")
        lines.append(section.description)
        lines.append("")
        if not section.evidence_ids:
            lines.append("- No evidence selected.")
            lines.append("")
            continue
        for evidence_id in section.evidence_ids[:8]:
            evidence = evidence_by_id[evidence_id]
            page = f", page {evidence.source.page_number}" if evidence.source.page_number is not None else ""
            summary = evidence.summary or make_highlight(evidence.text)
            detail = f"{evidence.evidence_type}"
            if evidence.metrics:
                detail += f"; metrics: {', '.join(evidence.metrics[:4])}"
            if evidence.signal_tags:
                detail += f"; signals: {', '.join(evidence.signal_tags[:5])}"
            lines.append(f"- [{evidence_id}] {summary}")
            lines.append(f"  Type: {detail}")
            lines.append(f"  Source: {evidence.source.source_pdf}{page}")
        lines.append("")

    lines.append("## Visual Assets")
    if not profile.visual_assets:
        lines.append("- No visual assets selected.")
    for asset in profile.visual_assets:
        page = f", page {asset.source.page_number}" if asset.source.page_number is not None else ""
        caption = asset.caption or asset.description or asset.asset_type
        lines.append(f"- [{asset.asset_id}] {asset.asset_type} for {asset.selected_for}: {caption}")
        lines.append(f"  Path: {asset.path}")
        lines.append(f"  Source: {asset.source.source_pdf}{page}")
    lines.append("")
    return "\n".join(lines)


def write_curated_profile(profile: CuratedCompanyProfile, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{profile.company_id}_{profile.role}_curated"
    json_path = output_dir / f"{stem}.json"
    markdown_path = output_dir / f"{stem}.md"
    json_path.write_text(json.dumps(profile.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    markdown_path.write_text(profile_to_markdown(profile), encoding="utf-8")
    return json_path, markdown_path
