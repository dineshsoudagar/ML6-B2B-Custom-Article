from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.schemas.pdf_context import CompanyRole, SourceReference, json_ready


@dataclass(frozen=True, slots=True)
class CuratedEvidence:
    evidence_id: str
    chunk_id: str
    company_id: str
    role: CompanyRole
    text: str
    source: SourceReference
    kind: str
    section_path: tuple[str, ...]
    categories: tuple[str, ...]
    matched_terms: tuple[str, ...]
    score: float
    summary: str = ""
    evidence_type: str = "general"
    metrics: tuple[str, ...] = ()
    entities: tuple[str, ...] = ()
    signal_tags: tuple[str, ...] = ()
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class CuratedSection:
    section_id: str
    title: str
    category: str
    role: CompanyRole
    description: str
    evidence_ids: tuple[str, ...]
    highlights: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CuratedVisualAsset:
    asset_id: str
    image_id: str
    company_id: str
    role: CompanyRole
    asset_type: str
    selected_for: str
    path: Path | None
    caption: str
    description: str
    source: SourceReference
    score: float
    classification_source: str
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class CuratedCompanyProfile:
    company_id: str
    role: CompanyRole
    source_pdf: str
    curated_at: datetime
    input_stats: dict[str, int]
    sections: tuple[CuratedSection, ...]
    visual_assets: tuple[CuratedVisualAsset, ...]
    evidence: tuple[CuratedEvidence, ...]
    warnings: tuple[str, ...] = ()
    curation_metadata: dict[str, Any] | None = None
    curator_name: str = "deterministic_company_context_curator_v2"

    def to_dict(self) -> dict[str, Any]:
        return json_ready(asdict(self))


def now_utc() -> datetime:
    return datetime.now(UTC)
