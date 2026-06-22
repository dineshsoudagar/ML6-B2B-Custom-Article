from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ArtifactRef(BaseModel):
    path: str
    url: str = ""
    data: dict[str, Any] | None = None


class ArticleArtifact(BaseModel):
    json_path: str
    json_url: str = ""
    markdown_path: str
    markdown_url: str = ""
    article_json: dict[str, Any] = Field(default_factory=dict)
    article_markdown: str = ""


class ArticleArtifactsResponse(BaseModel):
    pair: str
    run_id: str
    article_index: ArtifactRef | None = None
    articles: list[ArticleArtifact] = Field(default_factory=list)


class GenerateArticleResponse(ArticleArtifactsResponse):
    status: str
    run_dir: str
    manifest_path: str
    manifest: dict[str, Any] = Field(default_factory=dict)
    asset_catalogs: dict[str, ArtifactRef] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    error: str = ""

