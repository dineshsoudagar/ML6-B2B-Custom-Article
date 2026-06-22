from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from app.schemas.pdf_context import json_ready

AssetRole = Literal["sender", "receiver"]
Confidence = Literal["high", "medium", "low"]


@dataclass(frozen=True, slots=True)
class EvidencePack:
    pack_id: str
    title: str
    receiver_categories: tuple[str, ...]
    sender_categories: tuple[str, ...]
    receiver_evidence_ids: tuple[str, ...]
    sender_evidence_ids: tuple[str, ...]
    receiver_terms: tuple[str, ...]
    sender_terms: tuple[str, ...]
    score: float


@dataclass(frozen=True, slots=True)
class PairAssetRecommendation:
    asset_id: str
    role: AssetRole
    usage: str
    reason: str


@dataclass(frozen=True, slots=True)
class OpportunityScore:
    total: float
    receiver_need: float
    sender_fit: float
    evidence_strength: float
    asset_support: float
    rationale: str


@dataclass(frozen=True, slots=True)
class OpportunityTopic:
    topic_id: str
    rank: int
    selected_for_article: bool
    title: str
    receiver_problem: str
    sender_capability: str
    business_impact: str
    why_now: str
    article_angle: str
    sender_evidence_ids: tuple[str, ...]
    receiver_evidence_ids: tuple[str, ...]
    recommended_sender_assets: tuple[PairAssetRecommendation, ...]
    recommended_receiver_assets: tuple[PairAssetRecommendation, ...]
    score: OpportunityScore
    confidence: Confidence
    evidence_pack_id: str = ""


@dataclass(frozen=True, slots=True)
class PairOpportunityReport:
    sender_id: str
    receiver_id: str
    generated_at: datetime
    provider: str
    model: str
    sender_source_pdf: str
    receiver_source_pdf: str
    evidence_packs: tuple[EvidencePack, ...]
    opportunity_topics: tuple[OpportunityTopic, ...]
    warnings: tuple[str, ...] = ()
    schema_name: str = "pair_opportunity_report_v1"

    def to_dict(self) -> dict[str, Any]:
        return json_ready(asdict(self))


def now_utc() -> datetime:
    return datetime.now(UTC)


def opportunity_map_json_schema() -> dict[str, Any]:
    asset_schema = {
        "type": "object",
        "properties": {
            "asset_id": {"type": "string"},
            "usage": {"type": "string"},
            "reason": {"type": "string"},
        },
        "required": ["asset_id", "usage", "reason"],
    }
    score_schema = {
        "type": "object",
        "properties": {
            "total": {"type": "number"},
            "receiver_need": {"type": "number"},
            "sender_fit": {"type": "number"},
            "evidence_strength": {"type": "number"},
            "asset_support": {"type": "number"},
            "rationale": {"type": "string"},
        },
        "required": ["total", "receiver_need", "sender_fit", "evidence_strength", "asset_support", "rationale"],
    }
    topic_schema = {
        "type": "object",
        "properties": {
            "topic_id": {"type": "string"},
            "evidence_pack_id": {"type": "string"},
            "rank": {"type": "integer"},
            "selected_for_article": {"type": "boolean"},
            "title": {"type": "string"},
            "receiver_problem": {"type": "string"},
            "sender_capability": {"type": "string"},
            "business_impact": {"type": "string"},
            "why_now": {"type": "string"},
            "article_angle": {"type": "string"},
            "sender_evidence_ids": {"type": "array", "items": {"type": "string"}},
            "receiver_evidence_ids": {"type": "array", "items": {"type": "string"}},
            "recommended_sender_assets": {"type": "array", "items": asset_schema},
            "recommended_receiver_assets": {"type": "array", "items": asset_schema},
            "score": score_schema,
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        },
        "required": [
            "topic_id",
            "evidence_pack_id",
            "rank",
            "selected_for_article",
            "title",
            "receiver_problem",
            "sender_capability",
            "business_impact",
            "why_now",
            "article_angle",
            "sender_evidence_ids",
            "receiver_evidence_ids",
            "recommended_sender_assets",
            "recommended_receiver_assets",
            "score",
            "confidence",
        ],
    }
    return {
        "type": "object",
        "properties": {
            "opportunity_topics": {"type": "array", "items": topic_schema},
            "warnings": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["opportunity_topics", "warnings"],
    }


def pair_asset_recommendation_from_dict(value: dict[str, Any], *, role: AssetRole) -> PairAssetRecommendation:
    return PairAssetRecommendation(
        asset_id=str(value.get("asset_id") or "").strip(),
        role=role,
        usage=str(value.get("usage") or "").strip(),
        reason=str(value.get("reason") or "").strip(),
    )
