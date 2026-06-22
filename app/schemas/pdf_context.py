from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

CompanyRole = Literal["sender", "receiver"]
ChunkKind = Literal["heading", "text", "table", "list", "image", "unknown"]


@dataclass(frozen=True, slots=True)
class SourceReference:
    source_pdf: str
    page_number: int | None = None
    bbox: tuple[float, float, float, float] | None = None


@dataclass(frozen=True, slots=True)
class ParsedPdfChunk:
    chunk_id: str
    company_id: str
    role: CompanyRole
    kind: ChunkKind
    text: str
    source: SourceReference
    section_path: tuple[str, ...] = ()
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ParsedPdfImage:
    image_id: str
    company_id: str
    role: CompanyRole
    source: SourceReference
    path: Path | None = None
    caption: str = ""
    description: str = ""
    asset_type: str = "raw_extracted_image"
    vlm_caption: str = ""
    classification_source: str = "raw_extraction"
    width: int | None = None
    height: int | None = None
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ParsedPdfDocument:
    company_id: str
    role: CompanyRole
    source_pdf: str
    parsed_at: datetime
    markdown: str
    chunks: tuple[ParsedPdfChunk, ...]
    images: tuple[ParsedPdfImage, ...] = ()
    parser_name: str = "docling"

    def to_dict(self) -> dict[str, Any]:
        return json_ready(asdict(self))


def now_utc() -> datetime:
    return datetime.now(UTC)


def json_ready(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple | list):
        return [json_ready(item) for item in value]
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    return value
