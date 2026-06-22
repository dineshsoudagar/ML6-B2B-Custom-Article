from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Literal

from app.schemas.pdf_context import json_ready

ArticleAssetRole = Literal["sender", "receiver"]


@dataclass(frozen=True, slots=True)
class ArticleBody:
    headline: str
    subheadline: str
    body_blocks: tuple[str, ...]
    pull_quote: str
    cta: str
    selling_points: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ArticleAsset:
    asset_id: str
    role: ArticleAssetRole
    usage: str
    reason: str
    path: str = ""
    caption: str = ""
    description: str = ""
    asset_type: str = ""
    source_pdf: str = ""
    page_number: int | None = None


@dataclass(frozen=True, slots=True)
class ArticleContact:
    email: str
    phone: str
    source: Literal["extracted", "placeholder"]


@dataclass(frozen=True, slots=True)
class ArticleSource:
    role: ArticleAssetRole
    company_id: str
    evidence_id: str
    source_pdf: str
    page_number: int | None
    snippet: str


@dataclass(frozen=True, slots=True)
class ArticleLayoutConstraints:
    template_id: str
    headline_max_words: int = 12
    subheadline_max_words: int = 24
    body_block_count: int = 3
    body_max_words: int = 350
    selling_point_count: int = 3
    selling_point_max_words: int = 18
    pull_quote_max_words: int = 18
    cta_max_words: int = 12
    required_asset_count: int = 3
    additional_image_count: int = 1


@dataclass(frozen=True, slots=True)
class GeneratedArticle:
    template_id: str
    sender_id: str
    receiver_id: str
    topic_id: str
    topic_rank: int
    topic_title: str
    generated_at: datetime
    provider: str
    model: str
    article: ArticleBody
    assets: tuple[ArticleAsset, ...]
    contact: ArticleContact
    sources: tuple[ArticleSource, ...]
    layout_constraints: ArticleLayoutConstraints
    human_prompt: str = ""
    warnings: tuple[str, ...] = ()
    schema_name: str = "b2b_article_v1"

    def to_dict(self) -> dict[str, Any]:
        return json_ready(asdict(self))


def now_utc() -> datetime:
    return datetime.now(UTC)


def article_json_schema(*, constraints: ArticleLayoutConstraints) -> dict[str, Any]:
    asset_schema = {
        "type": "object",
        "properties": {
            "asset_id": {"type": "string"},
            "role": {"type": "string", "enum": ["sender", "receiver"]},
            "usage": {"type": "string"},
            "reason": {"type": "string"},
            "path": {"type": "string"},
            "caption": {"type": "string"},
            "description": {"type": "string"},
            "asset_type": {"type": "string"},
            "source_pdf": {"type": "string"},
            "page_number": {"type": ["integer", "null"]},
        },
        "required": ["asset_id", "role", "usage", "reason"],
    }
    return {
        "type": "object",
        "properties": {
            "article": {
                "type": "object",
                "properties": {
                    "headline": {"type": "string"},
                    "subheadline": {"type": "string"},
                    "body_blocks": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": constraints.body_block_count,
                        "maxItems": constraints.body_block_count,
                    },
                    "selling_points": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": constraints.selling_point_count,
                        "maxItems": constraints.selling_point_count,
                    },
                    "pull_quote": {"type": "string"},
                    "cta": {"type": "string"},
                },
                "required": ["headline", "subheadline", "body_blocks", "selling_points", "pull_quote", "cta"],
            },
            "assets": {"type": "array", "items": asset_schema},
            "contact": {
                "type": "object",
                "properties": {
                    "email": {"type": "string"},
                    "phone": {"type": "string"},
                    "source": {"type": "string", "enum": ["extracted", "placeholder"]},
                },
                "required": ["email", "phone", "source"],
            },
            "source_evidence_ids": {
                "type": "object",
                "properties": {
                    "sender": {"type": "array", "items": {"type": "string"}},
                    "receiver": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["sender", "receiver"],
            },
            "warnings": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["article", "assets", "source_evidence_ids", "warnings"],
    }


def article_asset_from_dict(value: dict[str, Any]) -> ArticleAsset:
    role = str(value.get("role") or "").strip().lower()
    if role not in {"sender", "receiver"}:
        role = "sender"
    return ArticleAsset(
        asset_id=str(value.get("asset_id") or "").strip(),
        role=role,  # type: ignore[arg-type]
        usage=str(value.get("usage") or "").strip(),
        reason=str(value.get("reason") or "").strip(),
        path=str(value.get("path") or "").strip(),
        caption=str(value.get("caption") or "").strip(),
        description=str(value.get("description") or "").strip(),
        asset_type=str(value.get("asset_type") or "").strip(),
        source_pdf=str(value.get("source_pdf") or "").strip(),
        page_number=value.get("page_number") if isinstance(value.get("page_number"), int) else None,
    )
