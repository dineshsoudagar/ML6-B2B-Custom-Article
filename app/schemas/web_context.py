from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

CompanyRole = Literal["sender", "receiver"]


@dataclass(frozen=True, slots=True)
class ScrapedPage:
    url: str
    title: str
    headings: tuple[str, ...] = ()
    paragraphs: tuple[str, ...] = ()
    bullets: tuple[str, ...] = ()
    error: str | None = None

    @property
    def has_text(self) -> bool:
        return bool(self.headings or self.paragraphs or self.bullets)


@dataclass(frozen=True, slots=True)
class ScrapedImage:
    source_url: str
    image_url: str
    path: Path
    alt_text: str = ""
    content_type: str = ""


@dataclass(frozen=True, slots=True)
class CompanyWebContext:
    company_id: str
    role: CompanyRole
    root_url: str
    crawled_at: datetime
    pages: tuple[ScrapedPage, ...]
    images: tuple[ScrapedImage, ...] = ()
