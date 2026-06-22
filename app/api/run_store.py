from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from app.api.schemas import ArtifactRef, ArticleArtifact, ArticleArtifactsResponse
from app.services.b2b_pipeline_runner import slugify, utc_run_id

SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_runs_root() -> Path:
    return project_root() / "data" / "runs"


def default_uploads_root() -> Path:
    return project_root() / "data" / "uploads"


def pair_slug(sender_id: str, receiver_id: str) -> str:
    return f"{slugify(sender_id)}-{slugify(receiver_id)}"


def validate_segment(value: str, *, name: str) -> str:
    if value in {"", ".", ".."} or not SAFE_SEGMENT_RE.match(value):
        raise ValueError(f"Invalid {name}: {value}")
    return value


def run_dir_for_pair(runs_root: Path, pair: str, run_id: str) -> Path:
    pair = validate_segment(pair, name="pair")
    run_id = validate_segment(run_id, name="run_id")
    path = runs_root / pair / run_id
    ensure_within(path, runs_root)
    return path


def unique_run_id(*, pair: str, runs_root: Path, uploads_root: Path) -> str:
    base = utc_run_id()
    for index in range(100):
        run_id = base if index == 0 else f"{base}-{index:02d}"
        if not (runs_root / pair / run_id).exists() and not (uploads_root / pair / run_id).exists():
            return run_id
    raise RuntimeError(f"Could not allocate a unique run id for {pair}.")


def ensure_within(path: Path, root: Path) -> None:
    resolved_path = path.resolve(strict=False)
    resolved_root = root.resolve(strict=False)
    if resolved_path != resolved_root and resolved_root not in resolved_path.parents:
        raise ValueError(f"Path is outside allowed root: {path}")


def read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Artifact does not exist: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Artifact is not valid JSON: {path}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object artifact: {path}")
    return payload


def read_text_if_exists(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def load_manifest(*, runs_root: Path, pair: str, run_id: str) -> dict[str, Any]:
    run_dir = run_dir_for_pair(runs_root, pair, run_id)
    return read_json(run_dir / "manifest.json")


def collect_article_artifacts(
    *,
    runs_root: Path,
    pair: str,
    run_id: str,
    static_prefix: str = "/artifacts/runs",
) -> ArticleArtifactsResponse:
    run_dir = run_dir_for_pair(runs_root, pair, run_id)
    articles_dir = run_dir / "articles"
    ensure_within(articles_dir, runs_root)

    index_path = articles_dir / "article_index.json"
    article_index = (
        ArtifactRef(
            path=str(index_path),
            url=artifact_url(index_path, run_dir=run_dir, pair=pair, run_id=run_id, static_prefix=static_prefix),
            data=read_json(index_path),
        )
        if index_path.exists()
        else None
    )

    articles: list[ArticleArtifact] = []
    for json_path in sorted(articles_dir.glob("*_article.json")):
        ensure_within(json_path, runs_root)
        markdown_path = json_path.with_suffix(".md")
        article_json = read_json(json_path)
        attach_asset_urls(article_json, run_dir=run_dir, pair=pair, run_id=run_id, static_prefix=static_prefix)
        articles.append(
            ArticleArtifact(
                json_path=str(json_path),
                json_url=artifact_url(json_path, run_dir=run_dir, pair=pair, run_id=run_id, static_prefix=static_prefix),
                markdown_path=str(markdown_path),
                markdown_url=artifact_url(markdown_path, run_dir=run_dir, pair=pair, run_id=run_id, static_prefix=static_prefix)
                if markdown_path.exists()
                else "",
                article_json=article_json,
                article_markdown=read_text_if_exists(markdown_path),
            )
        )

    return ArticleArtifactsResponse(pair=pair, run_id=run_id, article_index=article_index, articles=articles)


def collect_asset_catalogs(
    *,
    runs_root: Path,
    pair: str,
    run_id: str,
    static_prefix: str = "/artifacts/runs",
) -> dict[str, ArtifactRef]:
    run_dir = run_dir_for_pair(runs_root, pair, run_id)
    catalog_paths = {
        "sender_images": run_dir / "images" / "sender_images.json",
        "receiver_images": run_dir / "images" / "receiver_images.json",
        "top_assets": run_dir / "images" / "top_assets.json",
    }
    catalogs: dict[str, ArtifactRef] = {}
    for key, path in catalog_paths.items():
        if not path.exists():
            continue
        data = read_json(path)
        attach_catalog_asset_urls(data, run_dir=run_dir, pair=pair, run_id=run_id, static_prefix=static_prefix)
        catalogs[key] = ArtifactRef(
            path=str(path),
            url=artifact_url(path, run_dir=run_dir, pair=pair, run_id=run_id, static_prefix=static_prefix),
            data=data,
        )
    return catalogs


def attach_asset_urls(
    article_json: dict[str, Any],
    *,
    run_dir: Path,
    pair: str,
    run_id: str,
    static_prefix: str,
) -> None:
    assets = article_json.get("assets")
    if not isinstance(assets, list):
        return
    for asset in assets:
        if not isinstance(asset, dict):
            continue
        url = artifact_url_from_value(
            asset.get("path"),
            run_dir=run_dir,
            pair=pair,
            run_id=run_id,
            static_prefix=static_prefix,
        )
        if url:
            asset["url"] = url


def attach_catalog_asset_urls(
    catalog_json: dict[str, Any],
    *,
    run_dir: Path,
    pair: str,
    run_id: str,
    static_prefix: str,
) -> None:
    for key in ("assets", "images"):
        records = catalog_json.get(key)
        if not isinstance(records, list):
            continue
        for record in records:
            if not isinstance(record, dict):
                continue
            url = artifact_url_from_value(
                record.get("path"),
                run_dir=run_dir,
                pair=pair,
                run_id=run_id,
                static_prefix=static_prefix,
            )
            if url:
                record["url"] = url


def artifact_url_from_value(
    value: Any,
    *,
    run_dir: Path,
    pair: str,
    run_id: str,
    static_prefix: str,
) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    return artifact_url(Path(raw), run_dir=run_dir, pair=pair, run_id=run_id, static_prefix=static_prefix)


def artifact_url(path: Path, *, run_dir: Path, pair: str, run_id: str, static_prefix: str = "/artifacts/runs") -> str:
    resolved_run_dir = run_dir.resolve(strict=False)
    candidates = [path] if path.is_absolute() else [resolved_run_dir / path, project_root() / path]
    for candidate in candidates:
        resolved = candidate.resolve(strict=False)
        try:
            relative = resolved.relative_to(resolved_run_dir)
        except ValueError:
            continue
        return f"{static_prefix.rstrip('/')}/{pair}/{run_id}/{relative.as_posix()}"
    return ""

