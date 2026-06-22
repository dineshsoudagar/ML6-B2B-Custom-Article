from __future__ import annotations

import json
import re
import shutil
import time
import hashlib
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Literal

from app.schemas.pdf_context import CompanyRole, ParsedPdfDocument, json_ready
from app.schemas.b2b_article import ArticleLayoutConstraints
from app.services.b2b_article_generator import (
    DEFAULT_ARTICLE_MAX_COMPLETION_TOKENS,
    DEFAULT_TEMPLATE_ID,
    build_prompt_opportunity_map,
    build_article_prompt_payload,
    generate_articles_from_files,
    generate_prompt_article_from_files,
    select_opportunity_topics,
    write_article_index,
    write_article_prompt,
    write_generated_article,
)
from app.services.b2b_opportunity_matcher import (
    DEFAULT_MAX_COMPLETION_TOKENS,
    DEFAULT_UNSLOTH_API_KEY_ENV,
    DEFAULT_UNSLOTH_BASE_URL,
    DEFAULT_UNSLOTH_MODEL,
    build_evidence_packs,
    build_pair_prompt,
    build_pair_prompt_payload,
    match_b2b_opportunities_from_files,
    write_pair_opportunity_report,
)
from app.services.company_context_curator import curate_company_context_from_file, write_curated_profile
from app.services.docling_pdf_parser import parse_pdf_with_docling_batched, write_parsed_document
from app.services.vlm_image_parser import (
    DEFAULT_VLM_CLASSIFIER_MODEL,
    DEFAULT_VLM_MODEL,
    enrich_images_with_vlm,
)
from app.services.progress import ProgressReporter, elapsed_since, progress_iter
from app.services.visual_asset_catalog import write_parsed_image_catalog, write_top_asset_catalog

PipelineStatus = Literal["running", "completed", "failed"]
StageStatus = Literal["completed", "failed"]
ProviderName = Literal["mock", "unsloth"]
AssetCatalogProviderName = Literal["auto", "deterministic", "unsloth"]


class B2BPipelineRunError(RuntimeError):
    def __init__(self, message: str, *, result: PipelineRunResult | None = None) -> None:
        super().__init__(message)
        self.result = result


@dataclass(frozen=True, slots=True)
class PipelineRunConfig:
    sender_pdf: Path
    receiver_pdf: Path
    sender_id: str
    receiver_id: str
    out_dir: Path = Path("data/runs")
    run_id: str = ""
    force: bool = False
    ocr: bool = False
    extract_images: bool = True
    image_scale: float = 2.0
    batch_size: int = 25
    sender_pages: str | None = None
    receiver_pages: str | None = None
    vlm: bool = True
    vlm_model: str = DEFAULT_VLM_MODEL
    vlm_classifier_model: str = DEFAULT_VLM_CLASSIFIER_MODEL
    vlm_no_classifier: bool = False
    vlm_max_images: int | None = None
    vlm_device: str = "auto"
    vlm_use_fp16: bool = True
    max_evidence_per_section: int = 20
    max_assets: int = 24
    opportunity_provider: ProviderName = "unsloth"
    article_provider: ProviderName = "unsloth"
    base_url: str = DEFAULT_UNSLOTH_BASE_URL
    model: str = DEFAULT_UNSLOTH_MODEL
    api_key_env: str = DEFAULT_UNSLOTH_API_KEY_ENV
    timeout: float = 600.0
    opportunity_temperature: float = 0.1
    article_temperature: float = 0.2
    opportunity_max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS
    article_max_completion_tokens: int = DEFAULT_ARTICLE_MAX_COMPLETION_TOKENS
    max_evidence_per_pack: int = 4
    max_assets_per_role: int = 4
    candidate_count: int = 10
    template_id: str = DEFAULT_TEMPLATE_ID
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
    asset_catalog_limit: int = 20
    asset_catalog_provider: AssetCatalogProviderName = "auto"
    asset_catalog_timeout: float = 120.0
    asset_catalog_temperature: float = 0.0
    asset_catalog_max_completion_tokens: int = 2048
    topic_ids: tuple[str, ...] = ()
    ranks: tuple[int, ...] = ()
    top_n: int | None = None
    all_articles: bool = False
    article_prompt: str = ""
    prompt_evidence_count: int = 4
    write_prompts: bool = True
    use_cache: bool = True
    verbose: bool = False

    def normalized(self) -> PipelineRunConfig:
        run_id = self.run_id or utc_run_id()
        return replace(
            self,
            sender_pdf=Path(self.sender_pdf),
            receiver_pdf=Path(self.receiver_pdf),
            out_dir=Path(self.out_dir),
            run_id=run_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return json_ready(asdict(self))


@dataclass(frozen=True, slots=True)
class PipelineStageResult:
    name: str
    status: StageStatus
    started_at: datetime
    completed_at: datetime
    duration_seconds: float = 0.0
    outputs: dict[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return json_ready(asdict(self))


@dataclass(frozen=True, slots=True)
class PipelineRunResult:
    status: PipelineStatus
    run_dir: Path
    manifest_path: Path
    started_at: datetime
    completed_at: datetime | None
    stages: tuple[PipelineStageResult, ...]
    outputs: dict[str, Any]
    warnings: tuple[str, ...]
    duration_seconds: float = 0.0
    error: str = ""
    schema_name: str = "b2b_pipeline_run_result_v1"

    def to_dict(self) -> dict[str, Any]:
        return json_ready(asdict(self))


@dataclass(frozen=True, slots=True)
class PipelineDependencies:
    parse_pdf: Callable[..., ParsedPdfDocument] = parse_pdf_with_docling_batched
    enrich_images: Callable[..., Any] = enrich_images_with_vlm
    write_parsed: Callable[..., tuple[Path, Path]] = write_parsed_document
    curate_from_file: Callable[..., Any] = curate_company_context_from_file
    write_curated: Callable[..., tuple[Path, Path]] = write_curated_profile
    match_opportunities_from_files: Callable[..., Any] = match_b2b_opportunities_from_files
    write_opportunity_report: Callable[..., tuple[Path, Path]] = write_pair_opportunity_report
    generate_articles_from_files: Callable[..., tuple[Any, ...]] = generate_articles_from_files
    generate_prompt_article_from_files: Callable[..., tuple[Any, ...]] = generate_prompt_article_from_files
    write_article: Callable[..., tuple[Path, Path]] = write_generated_article
    write_article_index: Callable[..., Path] = write_article_index
    write_parsed_image_catalog: Callable[..., Path] = write_parsed_image_catalog
    write_top_asset_catalog: Callable[..., Path] = write_top_asset_catalog


@dataclass(frozen=True, slots=True)
class PipelineCacheHit:
    run_dir: Path
    outputs: dict[str, Any]
    warnings: tuple[str, ...]


def run_b2b_pipeline(
    config: PipelineRunConfig,
    *,
    dependencies: PipelineDependencies | None = None,
    progress: ProgressReporter | None = None,
) -> PipelineRunResult:
    config = config.normalized()
    dependencies = dependencies or PipelineDependencies()
    progress = progress or ProgressReporter(enabled=config.verbose)
    run_dir = pipeline_run_dir(config)
    progress.line(f"Preparing run folder: {run_dir}")
    prepare_run_dir(run_dir=run_dir, out_dir=config.out_dir, force=config.force)
    manifest_path = run_dir / "manifest.json"
    started_at = now_utc()
    run_started_perf = time.perf_counter()
    stages: list[PipelineStageResult] = []
    outputs: dict[str, Any] = {"run_dir": str(run_dir), "manifest": str(manifest_path)}
    warnings: list[str] = []
    context: dict[str, Any] = {}

    write_manifest(
        config=config,
        manifest_path=manifest_path,
        status="running",
        started_at=started_at,
        stages=tuple(stages),
        outputs=outputs,
        warnings=tuple(warnings),
    )

    stage_plan: list[tuple[str, Callable[[], tuple[dict[str, Any], tuple[str, ...]]]]] = [
        ("parse_sender", lambda: _parse_context_pdf(config, dependencies, run_dir, progress, role="sender")),
        ("parse_receiver", lambda: _parse_context_pdf(config, dependencies, run_dir, progress, role="receiver")),
        ("curate_sender", lambda: _curate_profile(config, dependencies, run_dir, context, progress, role="sender")),
        ("curate_receiver", lambda: _curate_profile(config, dependencies, run_dir, context, progress, role="receiver")),
    ]
    if config.article_prompt.strip():
        stage_plan.append(("generate_prompt_article", lambda: _generate_prompt_article(config, dependencies, run_dir, context, progress)))
    else:
        stage_plan.extend(
            [
                ("match_opportunities", lambda: _match_opportunities(config, dependencies, run_dir, context, progress)),
                ("generate_articles", lambda: _generate_articles(config, dependencies, run_dir, context, progress)),
            ]
        )
    progress.line(f"Pipeline started: {config.sender_id} -> {config.receiver_id}")
    progress.line(f"Manifest: {manifest_path}")
    total_stages = len(stage_plan)

    for stage_index, (stage_name, stage_func) in enumerate(
        progress_iter(progress, stage_plan, desc="Pipeline stages", total=total_stages, unit="stage", leave=True),
        start=1,
    ):
        stage_started_at = now_utc()
        stage_started_perf = time.perf_counter()
        progress.stage_start(stage_index, total_stages, stage_name)
        try:
            stage_outputs, stage_warnings = stage_func()
        except Exception as exc:
            stage_elapsed = elapsed_since(stage_started_perf)
            progress.stage_failed(
                stage_index,
                total_stages,
                stage_name,
                elapsed_seconds=stage_elapsed,
                error=str(exc),
            )
            stage = PipelineStageResult(
                name=stage_name,
                status="failed",
                started_at=stage_started_at,
                completed_at=now_utc(),
                duration_seconds=round_seconds(stage_elapsed),
                error=str(exc),
            )
            stages.append(stage)
            run_elapsed = elapsed_since(run_started_perf)
            result = PipelineRunResult(
                status="failed",
                run_dir=run_dir,
                manifest_path=manifest_path,
                started_at=started_at,
                completed_at=now_utc(),
                stages=tuple(stages),
                outputs=outputs,
                warnings=tuple(warnings),
                duration_seconds=round_seconds(run_elapsed),
                error=f"{stage_name}: {exc}",
            )
            write_manifest(
                config=config,
                manifest_path=manifest_path,
                status="failed",
                started_at=started_at,
                stages=tuple(stages),
                outputs=outputs,
                warnings=tuple(warnings),
                error=result.error,
                completed_at=result.completed_at,
                duration_seconds=result.duration_seconds,
            )
            raise B2BPipelineRunError(result.error, result=result) from exc

        stage_elapsed = elapsed_since(stage_started_perf)
        stage = PipelineStageResult(
            name=stage_name,
            status="completed",
            started_at=stage_started_at,
            completed_at=now_utc(),
            duration_seconds=round_seconds(stage_elapsed),
            outputs=stage_outputs,
            warnings=stage_warnings,
        )
        stages.append(stage)
        outputs[stage_name] = stage_outputs
        context[stage_name] = stage_outputs
        warnings.extend(stage_warnings)
        progress.stage_done(
            stage_index,
            total_stages,
            stage_name,
            elapsed_seconds=stage_elapsed,
            warning_count=len(stage_warnings),
        )
        write_manifest(
            config=config,
            manifest_path=manifest_path,
            status="running",
            started_at=started_at,
            stages=tuple(stages),
            outputs=outputs,
            warnings=tuple(warnings),
        )

    result = PipelineRunResult(
        status="completed",
        run_dir=run_dir,
        manifest_path=manifest_path,
        started_at=started_at,
        completed_at=now_utc(),
        stages=tuple(stages),
        outputs=outputs,
        warnings=tuple(warnings),
        duration_seconds=round_seconds(elapsed_since(run_started_perf)),
    )
    write_manifest(
        config=config,
        manifest_path=manifest_path,
        status="completed",
        started_at=started_at,
        completed_at=result.completed_at,
        stages=tuple(stages),
        outputs=outputs,
        warnings=tuple(warnings),
        duration_seconds=result.duration_seconds,
    )
    progress.line(f"Pipeline completed in {format_duration(result.duration_seconds)}. Run directory: {run_dir}")
    return result


def _parse_context_pdf(
    config: PipelineRunConfig,
    dependencies: PipelineDependencies,
    run_dir: Path,
    progress: ProgressReporter,
    *,
    role: CompanyRole,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    company_id = config.sender_id if role == "sender" else config.receiver_id
    pdf_path = config.sender_pdf if role == "sender" else config.receiver_pdf
    pages = config.sender_pages if role == "sender" else config.receiver_pages
    output_dir = run_dir / "parsed" / role
    image_dir = output_dir / "images"
    cache_key = parse_stage_cache_key(config, role=role)
    cache_hit = find_stage_cache_hit(config, run_dir=run_dir, stage_name=f"parse_{role}", cache_key=cache_key)
    if cache_hit is not None:
        copy_cached_parse_artifacts(cache_hit, target_run_dir=run_dir, role=role)
        outputs = remap_cached_outputs(cache_hit.outputs, source_run_dir=cache_hit.run_dir, target_run_dir=run_dir)
        outputs.update(
            {
                "cache_key": cache_key,
                "cache_hit": True,
                "cache_source_run": cache_hit.run_dir.name,
            }
        )
        progress.step(f"Reused cached {role} parsed artifacts from run {cache_hit.run_dir.name}.")
        return outputs, cache_hit.warnings

    progress.step(
        f"Parsing {role} PDF: {pdf_path} "
        f"(pages={pages or 'all'}, images={'on' if config.extract_images else 'off'}, ocr={'on' if config.ocr else 'off'})"
    )
    parsed_document = dependencies.parse_pdf(
        pdf_path=pdf_path,
        company_id=company_id,
        role=role,
        do_ocr=config.ocr,
        extract_images=config.extract_images,
        image_output_dir=image_dir,
        image_scale=config.image_scale,
        batch_size=config.batch_size,
        pages=pages,
        progress=progress,
    )
    progress.step(f"Parsed {len(getattr(parsed_document, 'chunks', ()))} chunk(s), {len(getattr(parsed_document, 'images', ()))} image record(s).")
    if config.vlm:
        progress.step(
            f"Enriching {role} images with VLM "
            f"(device={config.vlm_device}, max_images={config.vlm_max_images or 'all'})"
        )
        enriched_images = dependencies.enrich_images(
            parsed_document.images,
            model_name=config.vlm_model,
            classifier_model_name=None if config.vlm_no_classifier else config.vlm_classifier_model,
            max_images=config.vlm_max_images,
            device=config.vlm_device,
            use_fp16=config.vlm_use_fp16,
            progress=progress,
        )
        parsed_document = replace(parsed_document, images=enriched_images)

    progress.step(f"Writing parsed {role} artifacts to {output_dir}")
    json_path, markdown_path = dependencies.write_parsed(parsed_document, output_dir)
    images_json_path = dependencies.write_parsed_image_catalog(
        parsed_document.images,
        output_dir / "images.json",
        role=role,
    )
    run_images_json_path = dependencies.write_parsed_image_catalog(
        parsed_document.images,
        run_dir / "images" / f"{role}_images.json",
        role=role,
    )
    return (
        {
            "json": str(json_path),
            "markdown": str(markdown_path),
            "images_dir": str(image_dir),
            "images_json": str(images_json_path),
            "run_images_json": str(run_images_json_path),
            "chunks": len(getattr(parsed_document, "chunks", ())),
            "images": len(getattr(parsed_document, "images", ())),
            "cache_key": cache_key,
            "cache_hit": False,
        },
        (),
    )


def _curate_profile(
    config: PipelineRunConfig,
    dependencies: PipelineDependencies,
    run_dir: Path,
    context: dict[str, Any],
    progress: ProgressReporter,
    *,
    role: CompanyRole,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    parsed_stage = f"parse_{role}"
    parsed_json = Path(context[parsed_stage]["json"]) if parsed_stage in context else run_dir / "parsed" / role / f"{company_id_for_role(config, role)}_{role}_parsed.json"
    output_dir = run_dir / "curated" / role
    cache_key = curate_stage_cache_key(config, context=context, role=role)
    cache_hit = find_stage_cache_hit(config, run_dir=run_dir, stage_name=f"curate_{role}", cache_key=cache_key)
    if cache_hit is not None:
        copy_cached_curate_artifacts(cache_hit, target_run_dir=run_dir, role=role)
        outputs = remap_cached_outputs(cache_hit.outputs, source_run_dir=cache_hit.run_dir, target_run_dir=run_dir)
        outputs.update(
            {
                "cache_key": cache_key,
                "cache_hit": True,
                "cache_source_run": cache_hit.run_dir.name,
            }
        )
        context[f"curate_{role}"] = {"json": str(outputs.get("json") or ""), "markdown": str(outputs.get("markdown") or "")}
        context[f"curate_{role}_profile"] = load_json_dict(Path(str(outputs.get("json") or "")))
        progress.step(f"Reused cached {role} curated profile from run {cache_hit.run_dir.name}.")
        return outputs, cache_hit.warnings

    progress.step(f"Curating {role} profile from {parsed_json}")
    profile = dependencies.curate_from_file(
        parsed_json,
        max_evidence_per_section=config.max_evidence_per_section,
        max_assets=config.max_assets,
    )
    progress.step(
        f"Curated {role}: {len(profile_list(profile, 'evidence'))} evidence record(s), "
        f"{len(profile_list(profile, 'visual_assets'))} visual asset(s)."
    )
    json_path, markdown_path = dependencies.write_curated(profile, output_dir)
    context[f"curate_{role}"] = {"json": str(json_path), "markdown": str(markdown_path)}
    top_asset_catalog = ""
    top_asset_catalog_warnings: tuple[str, ...] = ()
    asset_catalog_provider = ""
    if role == "receiver" and "curate_sender_profile" in context:
        asset_catalog_provider = resolve_asset_catalog_provider(config)
        progress.step(
            f"Writing combined top asset catalog to {run_dir / 'images' / 'top_assets.json'} "
            f"(provider={asset_catalog_provider})"
        )
        top_asset_catalog = str(
            dependencies.write_top_asset_catalog(
                sender_profile=context["curate_sender_profile"],
                receiver_profile=profile,
                output_path=run_dir / "images" / "top_assets.json",
                limit=config.asset_catalog_limit,
                provider=asset_catalog_provider,
                base_url=config.base_url,
                model=config.model,
                api_key_env=config.api_key_env,
                timeout=config.asset_catalog_timeout,
                temperature=config.asset_catalog_temperature,
                max_completion_tokens=config.asset_catalog_max_completion_tokens,
            )
        )
        top_asset_catalog_warnings = read_top_asset_catalog_warnings(Path(top_asset_catalog))
    context[f"curate_{role}_profile"] = profile
    return (
        {
            "json": str(json_path),
            "markdown": str(markdown_path),
            "top_asset_catalog": top_asset_catalog,
            "top_asset_catalog_provider": asset_catalog_provider,
            "evidence": len(profile_list(profile, "evidence")),
            "assets": len(profile_list(profile, "visual_assets")),
            "cache_key": cache_key,
            "cache_hit": False,
        },
        tuple(str(warning) for warning in profile_list(profile, "warnings")) + top_asset_catalog_warnings,
    )


def _match_opportunities(
    config: PipelineRunConfig,
    dependencies: PipelineDependencies,
    run_dir: Path,
    context: dict[str, Any],
    progress: ProgressReporter,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    sender_curated = Path(context["curate_sender"]["json"])
    receiver_curated = Path(context["curate_receiver"]["json"])
    output_dir = run_dir / "matched"
    cache_key = match_stage_cache_key(config, context=context)
    cache_hit = find_stage_cache_hit(config, run_dir=run_dir, stage_name="match_opportunities", cache_key=cache_key)
    if cache_hit is not None:
        copy_cached_match_artifacts(cache_hit, target_run_dir=run_dir)
        outputs = remap_cached_outputs(cache_hit.outputs, source_run_dir=cache_hit.run_dir, target_run_dir=run_dir)
        outputs.update(
            {
                "cache_key": cache_key,
                "cache_hit": True,
                "cache_source_run": cache_hit.run_dir.name,
            }
        )
        context["match_opportunities"] = {"json": str(outputs.get("json") or ""), "markdown": str(outputs.get("markdown") or ""), "prompt": str(outputs.get("prompt") or "")}
        progress.step(f"Reused cached opportunity map from run {cache_hit.run_dir.name}.")
        return outputs, cache_hit.warnings

    progress.step(
        f"Generating opportunity map with provider={config.opportunity_provider}, "
        f"candidate_count={config.candidate_count}, evidence_per_pack={config.max_evidence_per_pack}"
    )
    report = dependencies.match_opportunities_from_files(
        sender_curated_path=sender_curated,
        receiver_curated_path=receiver_curated,
        provider=config.opportunity_provider,
        base_url=config.base_url,
        model=config.model,
        api_key_env=config.api_key_env,
        max_evidence_per_pack=config.max_evidence_per_pack,
        max_assets_per_role=config.max_assets_per_role,
        candidate_count=config.candidate_count,
        timeout=config.timeout,
        temperature=config.opportunity_temperature,
        max_completion_tokens=config.opportunity_max_completion_tokens,
    )
    progress.step(f"Writing opportunity map with {len(getattr(report, 'opportunity_topics', ()))} topic(s) to {output_dir}")
    json_path, markdown_path = dependencies.write_opportunity_report(report, output_dir)
    prompt_path = ""
    if config.write_prompts:
        progress.step("Writing opportunity prompt.")
        prompt_path = str(write_opportunity_prompt(
            sender_curated_path=sender_curated,
            receiver_curated_path=receiver_curated,
            output_path=output_dir / "prompt.txt",
            max_evidence_per_pack=config.max_evidence_per_pack,
            candidate_count=config.candidate_count,
            max_assets_per_role=config.max_assets_per_role,
        ))
    context["match_opportunities"] = {"json": str(json_path), "markdown": str(markdown_path), "prompt": prompt_path}
    return (
        {
            "json": str(json_path),
            "markdown": str(markdown_path),
            "prompt": prompt_path,
            "topics": len(getattr(report, "opportunity_topics", ())),
            "cache_key": cache_key,
            "cache_hit": False,
        },
        tuple(str(warning) for warning in getattr(report, "warnings", ()) or ()),
    )


def _generate_articles(
    config: PipelineRunConfig,
    dependencies: PipelineDependencies,
    run_dir: Path,
    context: dict[str, Any],
    progress: ProgressReporter,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    opportunity_map = Path(context["match_opportunities"]["json"])
    sender_curated = Path(context["curate_sender"]["json"])
    receiver_curated = Path(context["curate_receiver"]["json"])
    output_dir = run_dir / "articles"

    progress.step(
        f"Generating articles with provider={config.article_provider}, "
        f"body_max_words={config.body_max_words}, required_assets={config.required_asset_count}"
    )
    articles = dependencies.generate_articles_from_files(
        opportunity_map_path=opportunity_map,
        sender_curated_path=sender_curated,
        receiver_curated_path=receiver_curated,
        provider=config.article_provider,
        base_url=config.base_url,
        model=config.model,
        api_key_env=config.api_key_env,
        template_id=config.template_id,
        constraints=article_constraints_from_config(config),
        topic_ids=config.topic_ids,
        ranks=config.ranks,
        top_n=config.top_n,
        all_topics=config.all_articles,
        timeout=config.timeout,
        temperature=config.article_temperature,
        max_completion_tokens=config.article_max_completion_tokens,
        prompt_output_dir=output_dir if config.write_prompts else None,
        progress=progress,
    )
    progress.step(f"Writing {len(articles)} article artifact set(s) to {output_dir}")
    article_paths = [
        dependencies.write_article(article, output_dir)
        for article in progress_iter(progress, articles, desc="Writing article files", total=len(articles), unit="article")
    ]
    index_path = dependencies.write_article_index(articles, output_dir)
    warnings = tuple(str(warning) for article in articles for warning in getattr(article, "warnings", ()) or ())
    return (
        {
            "index": str(index_path),
            "articles": [
                {"json": str(json_path), "markdown": str(markdown_path)}
                for json_path, markdown_path in article_paths
            ],
            "article_count": len(articles),
        },
        warnings,
    )


def _generate_prompt_article(
    config: PipelineRunConfig,
    dependencies: PipelineDependencies,
    run_dir: Path,
    context: dict[str, Any],
    progress: ProgressReporter,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    sender_curated = Path(context["curate_sender"]["json"])
    receiver_curated = Path(context["curate_receiver"]["json"])
    output_dir = run_dir / "articles"
    warnings: list[str] = []

    progress.step("Writing human prompt article request audit file.")
    prompt_request_path, request_warnings = write_prompt_article_request(
        sender_curated_path=sender_curated,
        receiver_curated_path=receiver_curated,
        output_path=output_dir / "prompt_request.json",
        article_prompt=config.article_prompt,
        prompt_evidence_count=config.prompt_evidence_count,
    )
    warnings.extend(request_warnings)

    prompt_path = ""

    progress.step(
        f"Generating one tailored article from human prompt with provider={config.article_provider}, "
        f"body_max_words={config.body_max_words}, evidence_per_side={config.prompt_evidence_count}"
    )
    articles = dependencies.generate_prompt_article_from_files(
        article_prompt=config.article_prompt,
        sender_curated_path=sender_curated,
        receiver_curated_path=receiver_curated,
        provider=config.article_provider,
        base_url=config.base_url,
        model=config.model,
        api_key_env=config.api_key_env,
        template_id=config.template_id,
        constraints=article_constraints_from_config(config),
        prompt_evidence_count=config.prompt_evidence_count,
        timeout=config.timeout,
        temperature=config.article_temperature,
        max_completion_tokens=config.article_max_completion_tokens,
        prompt_output_dir=output_dir if config.write_prompts else None,
        progress=progress,
    )
    if not articles:
        raise ValueError("Prompt article generation returned no articles.")
    if len(articles) > 1:
        warnings.append("Prompt mode generated more than one article; only the first article was written.")
        articles = tuple(articles[:1])

    progress.step(f"Writing tailored article artifact set to {output_dir}")
    article_paths = [
        dependencies.write_article(article, output_dir)
        for article in progress_iter(progress, articles, desc="Writing tailored article files", total=len(articles), unit="article")
    ]
    if config.write_prompts:
        prompt_paths = sorted(output_dir.glob("prompt_*.txt"))
        prompt_path = str(prompt_paths[0]) if prompt_paths else ""
    index_path = dependencies.write_article_index(articles, output_dir)
    warnings.extend(str(warning) for article in articles for warning in getattr(article, "warnings", ()) or ())
    return (
        {
            "prompt_request": str(prompt_request_path),
            "prompt": prompt_path,
            "index": str(index_path),
            "articles": [
                {"json": str(json_path), "markdown": str(markdown_path)}
                for json_path, markdown_path in article_paths
            ],
            "article_count": len(articles),
            "generation_mode": "human_prompt",
        },
        tuple(warnings),
    )


def write_opportunity_prompt(
    *,
    sender_curated_path: Path,
    receiver_curated_path: Path,
    output_path: Path,
    max_evidence_per_pack: int,
    candidate_count: int,
    max_assets_per_role: int,
) -> Path:
    sender_profile = json.loads(sender_curated_path.read_text(encoding="utf-8"))
    receiver_profile = json.loads(receiver_curated_path.read_text(encoding="utf-8"))
    evidence_packs = build_evidence_packs(
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        max_evidence_per_pack=max_evidence_per_pack,
        candidate_count=candidate_count,
    )
    payload = build_pair_prompt_payload(
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        evidence_packs=evidence_packs,
        max_assets_per_role=max_assets_per_role,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(build_pair_prompt(payload), encoding="utf-8")
    return output_path


def write_article_prompts(
    *,
    opportunity_map_path: Path,
    sender_curated_path: Path,
    receiver_curated_path: Path,
    output_dir: Path,
    constraints: ArticleLayoutConstraints,
    topic_ids: tuple[str, ...],
    ranks: tuple[int, ...],
    top_n: int | None,
    all_topics: bool,
    progress: ProgressReporter | None = None,
) -> tuple[Path, ...]:
    opportunity_map = json.loads(opportunity_map_path.read_text(encoding="utf-8"))
    sender_profile = json.loads(sender_curated_path.read_text(encoding="utf-8"))
    receiver_profile = json.loads(receiver_curated_path.read_text(encoding="utf-8"))
    topics = select_opportunity_topics(
        opportunity_map,
        topic_ids=topic_ids,
        ranks=ranks,
        top_n=top_n,
        all_topics=all_topics,
    )
    paths: list[Path] = []
    for topic in progress_iter(progress, topics, desc="Writing article prompts", total=len(topics), unit="prompt"):
        payload = build_article_prompt_payload(
            opportunity_map=opportunity_map,
            sender_profile=sender_profile,
            receiver_profile=receiver_profile,
            topic=topic,
            constraints=constraints,
        )
        paths.append(write_article_prompt(payload, output_dir))
    return tuple(paths)


def write_prompt_article_request(
    *,
    sender_curated_path: Path,
    receiver_curated_path: Path,
    output_path: Path,
    article_prompt: str,
    prompt_evidence_count: int,
) -> tuple[Path, tuple[str, ...]]:
    warnings: list[str] = []
    payload: dict[str, Any] = {
        "schema_name": "b2b_prompt_article_request_v1",
        "generation_mode": "human_prompt",
        "article_prompt": article_prompt,
        "prompt_evidence_count": prompt_evidence_count,
        "sender_curated_path": str(sender_curated_path),
        "receiver_curated_path": str(receiver_curated_path),
        "created_at": now_utc(),
    }
    try:
        sender_profile = json.loads(sender_curated_path.read_text(encoding="utf-8"))
        receiver_profile = json.loads(receiver_curated_path.read_text(encoding="utf-8"))
        payload["synthetic_opportunity_map"] = build_prompt_opportunity_map(
            sender_profile=sender_profile,
            receiver_profile=receiver_profile,
            article_prompt=article_prompt,
            evidence_count=prompt_evidence_count,
        )
    except Exception as exc:
        warning = f"Could not include synthetic prompt opportunity map in prompt_request.json: {exc}"
        warnings.append(warning)
    payload["warnings"] = warnings
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path, tuple(warnings)


def write_prompt_article_prompt(
    *,
    sender_curated_path: Path,
    receiver_curated_path: Path,
    output_dir: Path,
    article_prompt: str,
    constraints: ArticleLayoutConstraints,
    prompt_evidence_count: int,
) -> Path:
    sender_profile = json.loads(sender_curated_path.read_text(encoding="utf-8"))
    receiver_profile = json.loads(receiver_curated_path.read_text(encoding="utf-8"))
    opportunity_map = build_prompt_opportunity_map(
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        article_prompt=article_prompt,
        evidence_count=prompt_evidence_count,
    )
    topic = opportunity_map["opportunity_topics"][0]
    payload = build_article_prompt_payload(
        opportunity_map=opportunity_map,
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        topic=topic,
        constraints=constraints,
    )
    return write_article_prompt(payload, output_dir)


def article_constraints_from_config(config: PipelineRunConfig) -> ArticleLayoutConstraints:
    return ArticleLayoutConstraints(
        template_id=config.template_id,
        headline_max_words=config.headline_max_words,
        subheadline_max_words=config.subheadline_max_words,
        body_block_count=config.body_block_count,
        body_max_words=config.body_max_words,
        selling_point_count=config.selling_point_count,
        selling_point_max_words=config.selling_point_max_words,
        pull_quote_max_words=config.pull_quote_max_words,
        cta_max_words=config.cta_max_words,
        required_asset_count=config.required_asset_count,
        additional_image_count=config.additional_image_count,
    )


def resolve_asset_catalog_provider(config: PipelineRunConfig) -> Literal["deterministic", "unsloth"]:
    if config.asset_catalog_provider == "auto":
        return "unsloth" if config.opportunity_provider == "unsloth" else "deterministic"
    return config.asset_catalog_provider


def read_top_asset_catalog_warnings(path: Path) -> tuple[str, ...]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()
    warnings = payload.get("warnings", []) if isinstance(payload, dict) else []
    return tuple(f"Top asset catalog: {warning}" for warning in warnings if isinstance(warning, str))


def parse_stage_cache_key(config: PipelineRunConfig, *, role: CompanyRole) -> str:
    return stable_cache_key(
        {
            "cache_version": "parse_stage_v1",
            "role": role,
            "company_id": company_id_for_role(config, role),
            "pdf": pdf_cache_identity(pdf_path_for_role(config, role)),
            "pages": pages_for_role(config, role) or "",
            "ocr": config.ocr,
            "extract_images": config.extract_images,
            "image_scale": config.image_scale,
            "vlm": config.vlm,
            "vlm_model": config.vlm_model if config.vlm else "",
            "vlm_classifier_model": "" if not config.vlm or config.vlm_no_classifier else config.vlm_classifier_model,
            "vlm_no_classifier": config.vlm_no_classifier,
            "vlm_max_images": config.vlm_max_images,
            "vlm_use_fp16": config.vlm_use_fp16,
        }
    )


def curate_stage_cache_key(config: PipelineRunConfig, *, context: dict[str, Any], role: CompanyRole) -> str:
    payload: dict[str, Any] = {
        "cache_version": "curate_stage_v1",
        "role": role,
        "company_id": company_id_for_role(config, role),
        "parsed_cache_key": str(context.get(f"parse_{role}", {}).get("cache_key") or ""),
        "max_evidence_per_section": config.max_evidence_per_section,
        "max_assets": config.max_assets,
    }
    if role == "receiver":
        asset_provider = resolve_asset_catalog_provider(config)
        payload.update(
            {
                "sender_curate_cache_key": str(context.get("curate_sender", {}).get("cache_key") or ""),
                "asset_catalog_limit": config.asset_catalog_limit,
                "asset_catalog_provider": asset_provider,
                "asset_catalog_model": config.model if asset_provider == "unsloth" else "",
                "asset_catalog_temperature": config.asset_catalog_temperature if asset_provider == "unsloth" else 0.0,
                "asset_catalog_max_completion_tokens": config.asset_catalog_max_completion_tokens
                if asset_provider == "unsloth"
                else 0,
            }
        )
    return stable_cache_key(payload)


def match_stage_cache_key(config: PipelineRunConfig, *, context: dict[str, Any]) -> str:
    return stable_cache_key(
        {
            "cache_version": "match_stage_v1",
            "sender_curate_cache_key": str(context.get("curate_sender", {}).get("cache_key") or ""),
            "receiver_curate_cache_key": str(context.get("curate_receiver", {}).get("cache_key") or ""),
            "provider": config.opportunity_provider,
            "model": config.model if config.opportunity_provider == "unsloth" else "",
            "temperature": config.opportunity_temperature if config.opportunity_provider == "unsloth" else 0.0,
            "max_completion_tokens": config.opportunity_max_completion_tokens if config.opportunity_provider == "unsloth" else 0,
            "max_evidence_per_pack": config.max_evidence_per_pack,
            "max_assets_per_role": config.max_assets_per_role,
            "candidate_count": config.candidate_count,
        }
    )


def stable_cache_key(payload: dict[str, Any]) -> str:
    raw = json.dumps(json_ready(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def pdf_path_for_role(config: PipelineRunConfig, role: CompanyRole) -> Path:
    return config.sender_pdf if role == "sender" else config.receiver_pdf


def pages_for_role(config: PipelineRunConfig, role: CompanyRole) -> str | None:
    return config.sender_pages if role == "sender" else config.receiver_pages


def pdf_fingerprint(path: Path) -> dict[str, Any]:
    resolved = Path(path)
    if not resolved.exists() or not resolved.is_file():
        return {"path": str(path), "exists": False, "sha256": "", "size": 0}
    digest = hashlib.sha256()
    size = 0
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return {"path": str(path), "exists": True, "sha256": digest.hexdigest(), "size": size}


def pdf_cache_identity(path: Path) -> dict[str, Any]:
    fingerprint = pdf_fingerprint(path)
    return {
        "exists": fingerprint.get("exists"),
        "sha256": fingerprint.get("sha256"),
        "size": fingerprint.get("size"),
    }


def find_stage_cache_hit(
    config: PipelineRunConfig,
    *,
    run_dir: Path,
    stage_name: str,
    cache_key: str,
) -> PipelineCacheHit | None:
    if not config.use_cache:
        return None
    pair_dir = run_dir.parent
    if not pair_dir.exists():
        return None
    candidates = sorted(
        (path for path in pair_dir.iterdir() if path.is_dir()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    current = run_dir.resolve()
    for candidate in candidates:
        if candidate.resolve() == current:
            continue
        manifest_path = candidate / "manifest.json"
        if not manifest_path.exists():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if manifest.get("status") != "completed":
            continue
        outputs = manifest.get("outputs", {}).get(stage_name)
        if not isinstance(outputs, dict) or outputs.get("cache_key") != cache_key:
            continue
        return PipelineCacheHit(
            run_dir=candidate,
            outputs=outputs,
            warnings=stage_warnings_from_manifest(manifest, stage_name=stage_name),
        )
    return None


def stage_warnings_from_manifest(manifest: dict[str, Any], *, stage_name: str) -> tuple[str, ...]:
    stages = manifest.get("stages")
    if not isinstance(stages, list):
        return ()
    for stage in stages:
        if isinstance(stage, dict) and stage.get("name") == stage_name:
            warnings = stage.get("warnings")
            if isinstance(warnings, list):
                return tuple(str(warning) for warning in warnings if isinstance(warning, str))
    return ()


def copy_cached_parse_artifacts(cache_hit: PipelineCacheHit, *, target_run_dir: Path, role: CompanyRole) -> None:
    copy_cached_dir(cache_hit.run_dir / "parsed" / role, target_run_dir / "parsed" / role)
    copy_cached_file(cache_hit.run_dir / "images" / f"{role}_images.json", target_run_dir / "images" / f"{role}_images.json")


def copy_cached_curate_artifacts(cache_hit: PipelineCacheHit, *, target_run_dir: Path, role: CompanyRole) -> None:
    copy_cached_dir(cache_hit.run_dir / "curated" / role, target_run_dir / "curated" / role)
    if role == "receiver":
        copy_cached_file(cache_hit.run_dir / "images" / "top_assets.json", target_run_dir / "images" / "top_assets.json")


def copy_cached_match_artifacts(cache_hit: PipelineCacheHit, *, target_run_dir: Path) -> None:
    copy_cached_dir(cache_hit.run_dir / "matched", target_run_dir / "matched")


def copy_cached_dir(source: Path, target: Path) -> None:
    if not source.exists():
        return
    if target.exists():
        shutil.rmtree(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target)


def copy_cached_file(source: Path, target: Path) -> None:
    if not source.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def remap_cached_outputs(outputs: dict[str, Any], *, source_run_dir: Path, target_run_dir: Path) -> dict[str, Any]:
    return {
        str(key): remap_cached_value(value, source_run_dir=source_run_dir, target_run_dir=target_run_dir)
        for key, value in outputs.items()
    }


def remap_cached_value(value: Any, *, source_run_dir: Path, target_run_dir: Path) -> Any:
    if isinstance(value, dict):
        return {
            str(key): remap_cached_value(item, source_run_dir=source_run_dir, target_run_dir=target_run_dir)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [remap_cached_value(item, source_run_dir=source_run_dir, target_run_dir=target_run_dir) for item in value]
    if isinstance(value, str):
        return remap_cached_path_text(value, source_run_dir=source_run_dir, target_run_dir=target_run_dir)
    return value


def remap_cached_path_text(value: str, *, source_run_dir: Path, target_run_dir: Path) -> str:
    if not value or len(value) > 512:
        return value
    source_root = source_run_dir.resolve()
    for candidate in path_candidates(value, source_run_dir=source_run_dir):
        try:
            relative = candidate.resolve().relative_to(source_root)
        except (OSError, ValueError):
            continue
        return str(target_run_dir / relative)
    return value


def path_candidates(value: str, *, source_run_dir: Path) -> tuple[Path, ...]:
    raw = Path(value)
    if raw.is_absolute():
        return (raw,)
    return (raw.resolve(), (source_run_dir / raw).resolve())


def load_json_dict(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return payload if isinstance(payload, dict) else {}


def profile_list(profile: Any, field: str) -> list[Any]:
    if isinstance(profile, dict):
        value = profile.get(field)
    else:
        value = getattr(profile, field, None)
    return list(value) if isinstance(value, list | tuple) else []


def write_manifest(
    *,
    config: PipelineRunConfig,
    manifest_path: Path,
    status: PipelineStatus,
    started_at: datetime,
    stages: tuple[PipelineStageResult, ...],
    outputs: dict[str, Any],
    warnings: tuple[str, ...],
    error: str = "",
    completed_at: datetime | None = None,
    duration_seconds: float | None = None,
) -> Path:
    total_seconds = duration_seconds
    if total_seconds is None:
        total_seconds = max(((completed_at or now_utc()) - started_at).total_seconds(), 0.0)
    stage_timing = [
        {
            "name": stage.name,
            "status": stage.status,
            "duration_seconds": stage.duration_seconds,
            "duration": format_duration(stage.duration_seconds),
        }
        for stage in stages
    ]
    payload = {
        "schema_name": "b2b_pipeline_manifest_v1",
        "status": status,
        "started_at": started_at,
        "completed_at": completed_at,
        "timing": {
            "total_seconds": round_seconds(total_seconds),
            "total_duration": format_duration(total_seconds),
            "completed_stage_seconds": round_seconds(sum(stage.duration_seconds for stage in stages)),
            "stages": stage_timing,
        },
        "inputs": {
            "sender_pdf": str(config.sender_pdf),
            "receiver_pdf": str(config.receiver_pdf),
            "sender_pdf_fingerprint": pdf_fingerprint(config.sender_pdf),
            "receiver_pdf_fingerprint": pdf_fingerprint(config.receiver_pdf),
            "sender_id": config.sender_id,
            "receiver_id": config.receiver_id,
        },
        "config": config.to_dict(),
        "outputs": outputs,
        "warnings": list(dict.fromkeys(warnings)),
        "error": error,
        "stages": [stage.to_dict() for stage in stages],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def prepare_run_dir(*, run_dir: Path, out_dir: Path, force: bool) -> None:
    resolved_run_dir = run_dir.resolve()
    resolved_out_dir = out_dir.resolve()
    if not is_relative_to(resolved_run_dir, resolved_out_dir):
        raise ValueError(f"Refusing to use run directory outside output root: {run_dir}")
    if resolved_run_dir.exists():
        if not force:
            raise FileExistsError(f"Run directory already exists: {run_dir}. Use --force to overwrite it.")
        if resolved_run_dir == resolved_out_dir:
            raise ValueError("Refusing to remove the output root itself.")
        shutil.rmtree(resolved_run_dir)
    resolved_run_dir.mkdir(parents=True, exist_ok=False)


def pipeline_run_dir(config: PipelineRunConfig) -> Path:
    pair_dir = f"{slugify(config.sender_id)}-{slugify(config.receiver_id)}"
    return config.out_dir / pair_dir / config.run_id


def company_id_for_role(config: PipelineRunConfig, role: CompanyRole) -> str:
    return config.sender_id if role == "sender" else config.receiver_id


def is_relative_to(child: Path, parent: Path) -> bool:
    return child == parent or parent in child.parents


def now_utc() -> datetime:
    return datetime.now(UTC)


def utc_run_id() -> str:
    return now_utc().strftime("%Y%m%d-%H%M%S")


def round_seconds(value: float) -> float:
    return round(max(float(value), 0.0), 3)


def format_duration(seconds: float) -> str:
    seconds = max(float(seconds), 0.0)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, remainder = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m {remainder:.1f}s"
    hours, minutes = divmod(int(minutes), 60)
    return f"{hours}h {minutes}m {remainder:.1f}s"


def slugify(value: str, *, max_length: int = 96) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    slug = re.sub(r"-+", "-", slug)
    return slug[:max_length].strip("-") or "item"
