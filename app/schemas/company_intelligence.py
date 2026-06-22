from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.schemas.pdf_context import json_ready


@dataclass(frozen=True, slots=True)
class IntelligenceItem:
    title: str
    summary: str
    evidence_ids: tuple[str, ...]
    marketing_relevance: str = ""


@dataclass(frozen=True, slots=True)
class AssetRecommendation:
    asset_id: str
    usage: str
    reason: str


@dataclass(frozen=True, slots=True)
class ReceiverIntelligence:
    company_id: str
    source_pdf: str
    generated_at: datetime
    provider: str
    model: str
    business_model: IntelligenceItem
    core_operations: tuple[IntelligenceItem, ...]
    operational_challenges: tuple[IntelligenceItem, ...]
    strategic_priorities: tuple[IntelligenceItem, ...]
    technology_signals: tuple[IntelligenceItem, ...]
    sustainability_context: tuple[IntelligenceItem, ...]
    financial_context: tuple[IntelligenceItem, ...]
    stakeholders: tuple[IntelligenceItem, ...]
    pitch_relevance: tuple[IntelligenceItem, ...]
    recommended_assets: tuple[AssetRecommendation, ...]
    source_evidence_ids: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    schema_name: str = "receiver_intelligence_v1"

    def to_dict(self) -> dict[str, Any]:
        return json_ready(asdict(self))


def now_utc() -> datetime:
    return datetime.now(UTC)


def receiver_intelligence_json_schema() -> dict[str, Any]:
    item_schema = {
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "summary": {"type": "string"},
            "evidence_ids": {"type": "array", "items": {"type": "string"}},
            "marketing_relevance": {"type": "string"},
        },
        "required": ["title", "summary", "evidence_ids", "marketing_relevance"],
    }
    asset_schema = {
        "type": "object",
        "properties": {
            "asset_id": {"type": "string"},
            "usage": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["asset_id", "usage", "reason"],
    }
    return {
        "type": "object",
        "properties": {
            "business_model": item_schema,
            "core_operations": {"type": "array", "items": item_schema},
            "operational_challenges": {"type": "array", "items": item_schema},
            "strategic_priorities": {"type": "array", "items": item_schema},
            "technology_signals": {"type": "array", "items": item_schema},
            "sustainability_context": {"type": "array", "items": item_schema},
            "financial_context": {"type": "array", "items": item_schema},
            "stakeholders": {"type": "array", "items": item_schema},
            "pitch_relevance": {"type": "array", "items": item_schema},
            "recommended_assets": {"type": "array", "items": asset_schema},
            "source_evidence_ids": {"type": "array", "items": {"type": "string"}},
            "warnings": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "business_model",
            "core_operations",
            "operational_challenges",
            "strategic_priorities",
            "technology_signals",
            "sustainability_context",
            "financial_context",
            "stakeholders",
            "pitch_relevance",
            "recommended_assets",
            "source_evidence_ids",
            "warnings",
        ],
    }


def intelligence_item_from_dict(value: dict[str, Any]) -> IntelligenceItem:
    return IntelligenceItem(
        title=str(value.get("title") or "").strip(),
        summary=str(value.get("summary") or "").strip(),
        evidence_ids=tuple(str(item) for item in value.get("evidence_ids", []) if isinstance(item, str)),
        marketing_relevance=str(value.get("marketing_relevance") or "").strip(),
    )


def asset_recommendation_from_dict(value: dict[str, Any]) -> AssetRecommendation:
    return AssetRecommendation(
        asset_id=str(value.get("asset_id") or "").strip(),
        usage=str(value.get("usage") or "").strip(),
        reason=str(value.get("reason") or "").strip(),
    )
