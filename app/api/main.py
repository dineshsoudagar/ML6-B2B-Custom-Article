from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.run_store import (
    collect_article_artifacts,
    collect_asset_catalogs,
    default_runs_root,
    default_uploads_root,
    load_manifest,
    pair_slug,
    run_dir_for_pair,
    unique_run_id,
)
from app.api.schemas import GenerateArticleResponse
from app.services.b2b_opportunity_matcher import DEFAULT_UNSLOTH_BASE_URL, DEFAULT_UNSLOTH_MODEL
from app.services.b2b_pipeline_runner import B2BPipelineRunError, PipelineRunConfig, run_b2b_pipeline
from app.services.progress import ProgressReporter

RUNS_ROOT = default_runs_root()
UPLOADS_ROOT = default_uploads_root()
STATIC_ROOT = Path(__file__).resolve().parent / "static"
RUNS_STATIC_PREFIX = "/artifacts/runs"

app = FastAPI(title="B2B Article Pipeline API", version="1.0.0")
app.mount("/static", StaticFiles(directory=STATIC_ROOT), name="static")
app.mount(RUNS_STATIC_PREFIX, StaticFiles(directory=RUNS_ROOT, check_dir=False), name="run_artifacts")


@app.get("/", include_in_schema=False)
def web_ui() -> FileResponse:
    return FileResponse(STATIC_ROOT / "index.html")


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/config")
def get_config() -> dict[str, str]:
    return {
        "base_url": DEFAULT_UNSLOTH_BASE_URL,
        "model": DEFAULT_UNSLOTH_MODEL,
    }


@app.post("/api/generate-article", response_model=GenerateArticleResponse)
async def generate_article(
    sender_pdf: Annotated[UploadFile, File(...)],
    receiver_pdf: Annotated[UploadFile, File(...)],
    sender_id: Annotated[str, Form(...)],
    receiver_id: Annotated[str, Form(...)],
    article_mode: Annotated[Literal["prompt", "auto"], Form()] = "prompt",
    prompt: Annotated[str, Form()] = "",
    auto_article_count: Annotated[int, Form()] = 5,
    body_max_words: Annotated[int, Form()] = 350,
    selling_point_count: Annotated[int, Form()] = 3,
    selling_point_max_words: Annotated[int, Form()] = 18,
    body_block_count: Annotated[int, Form()] = 3,
    headline_max_words: Annotated[int, Form()] = 12,
    subheadline_max_words: Annotated[int, Form()] = 24,
    pull_quote_max_words: Annotated[int, Form()] = 18,
    cta_max_words: Annotated[int, Form()] = 12,
    required_asset_count: Annotated[int, Form()] = 3,
    additional_image_count: Annotated[int, Form()] = 1,
    asset_catalog_limit: Annotated[int, Form()] = 20,
    prompt_evidence_count: Annotated[int, Form()] = 4,
    article_provider: Annotated[Literal["mock", "unsloth"], Form()] = "unsloth",
    opportunity_provider: Annotated[Literal["mock", "unsloth"], Form()] = "unsloth",
    asset_catalog_provider: Annotated[Literal["auto", "deterministic", "unsloth"], Form()] = "auto",
    base_url: Annotated[str, Form()] = DEFAULT_UNSLOTH_BASE_URL,
    model: Annotated[str, Form()] = DEFAULT_UNSLOTH_MODEL,
    timeout: Annotated[float, Form()] = 600.0,
    extract_images: Annotated[bool, Form()] = True,
    ocr: Annotated[bool, Form()] = False,
    vlm: Annotated[bool, Form()] = True,
    write_prompts: Annotated[bool, Form()] = True,
    use_cache: Annotated[bool, Form()] = True,
    run_id: Annotated[str, Form()] = "",
    force: Annotated[bool, Form()] = False,
) -> GenerateArticleResponse | JSONResponse:
    validate_pdf_upload(sender_pdf, field_name="sender_pdf")
    validate_pdf_upload(receiver_pdf, field_name="receiver_pdf")
    article_prompt = prompt.strip() if article_mode == "prompt" else ""
    if article_mode == "prompt" and not article_prompt:
        raise HTTPException(status_code=400, detail="Prompt-guided mode requires a prompt.")
    bounded_auto_count = min(max(auto_article_count, 1), 10)

    pair = pair_slug(sender_id, receiver_id)
    effective_run_id = run_id.strip() or unique_run_id(pair=pair, runs_root=RUNS_ROOT, uploads_root=UPLOADS_ROOT)
    try:
        run_dir_for_pair(RUNS_ROOT, pair, effective_run_id)
        upload_dir = UPLOADS_ROOT / pair / effective_run_id
        upload_dir.mkdir(parents=True, exist_ok=True)
        sender_path = await save_upload(sender_pdf, upload_dir / "sender.pdf")
        receiver_path = await save_upload(receiver_pdf, upload_dir / "receiver.pdf")
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    config = PipelineRunConfig(
        sender_pdf=sender_path,
        receiver_pdf=receiver_path,
        sender_id=sender_id,
        receiver_id=receiver_id,
        out_dir=RUNS_ROOT,
        run_id=effective_run_id,
        force=force,
        use_cache=use_cache,
        ocr=ocr,
        extract_images=extract_images,
        vlm=vlm,
        opportunity_provider=opportunity_provider,
        article_provider=article_provider,
        base_url=base_url,
        model=model,
        timeout=timeout,
        headline_max_words=headline_max_words,
        subheadline_max_words=subheadline_max_words,
        body_block_count=body_block_count,
        body_max_words=body_max_words,
        selling_point_count=selling_point_count,
        selling_point_max_words=selling_point_max_words,
        pull_quote_max_words=pull_quote_max_words,
        cta_max_words=cta_max_words,
        required_asset_count=required_asset_count,
        additional_image_count=additional_image_count,
        asset_catalog_limit=asset_catalog_limit,
        asset_catalog_provider=asset_catalog_provider,
        top_n=bounded_auto_count if article_mode == "auto" else None,
        article_prompt=article_prompt,
        prompt_evidence_count=prompt_evidence_count,
        write_prompts=write_prompts,
        verbose=False,
    )

    try:
        result = await run_in_threadpool(run_b2b_pipeline, config, progress=ProgressReporter(enabled=False))
    except B2BPipelineRunError as exc:
        if exc.result is None:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        payload = build_generate_response(pair=pair, run_id=effective_run_id, status_code_error=exc.result.error)
        return JSONResponse(status_code=500, content=jsonable_encoder(payload))
    except (FileExistsError, ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return build_generate_response(pair=pair, run_id=result.run_dir.name)


@app.get("/api/runs/{pair}/{run_id}")
def get_run_status(pair: str, run_id: str) -> dict:
    try:
        return load_manifest(runs_root=RUNS_ROOT, pair=pair, run_id=run_id)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/runs/{pair}/{run_id}/articles")
def get_run_articles(pair: str, run_id: str) -> dict:
    try:
        return collect_article_artifacts(
            runs_root=RUNS_ROOT,
            pair=pair,
            run_id=run_id,
            static_prefix=RUNS_STATIC_PREFIX,
        ).model_dump()
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def build_generate_response(*, pair: str, run_id: str, status_code_error: str = "") -> GenerateArticleResponse:
    manifest = load_manifest(runs_root=RUNS_ROOT, pair=pair, run_id=run_id)
    articles = collect_article_artifacts(
        runs_root=RUNS_ROOT,
        pair=pair,
        run_id=run_id,
        static_prefix=RUNS_STATIC_PREFIX,
    )
    asset_catalogs = collect_asset_catalogs(
        runs_root=RUNS_ROOT,
        pair=pair,
        run_id=run_id,
        static_prefix=RUNS_STATIC_PREFIX,
    )
    run_dir = run_dir_for_pair(RUNS_ROOT, pair, run_id)
    return GenerateArticleResponse(
        pair=pair,
        run_id=run_id,
        status=str(manifest.get("status") or ("failed" if status_code_error else "completed")),
        run_dir=str(run_dir),
        manifest_path=str(run_dir / "manifest.json"),
        manifest=manifest,
        article_index=articles.article_index,
        articles=articles.articles,
        asset_catalogs=asset_catalogs,
        warnings=list(manifest.get("warnings", [])) if isinstance(manifest.get("warnings"), list) else [],
        error=status_code_error or str(manifest.get("error") or ""),
    )


def validate_pdf_upload(upload: UploadFile, *, field_name: str) -> None:
    filename = upload.filename or ""
    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail=f"{field_name} must be a PDF upload.")


async def save_upload(upload: UploadFile, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as output:
        while chunk := await upload.read(1024 * 1024):
            output.write(chunk)
    await upload.seek(0)
    return destination
