from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.b2b_article_generator import DEFAULT_ARTICLE_MAX_COMPLETION_TOKENS, DEFAULT_TEMPLATE_ID
from app.services.b2b_opportunity_matcher import (
    DEFAULT_MAX_COMPLETION_TOKENS,
    DEFAULT_UNSLOTH_API_KEY_ENV,
    DEFAULT_UNSLOTH_BASE_URL,
    DEFAULT_UNSLOTH_MODEL,
)
from app.services.b2b_pipeline_runner import B2BPipelineRunError, PipelineRunConfig, format_duration, run_b2b_pipeline
from app.services.progress import ProgressReporter
from app.services.vlm_image_parser import DEFAULT_VLM_CLASSIFIER_MODEL, DEFAULT_VLM_MODEL


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = config_from_args(args)
        progress = ProgressReporter(enabled=config.verbose)
        result = run_b2b_pipeline(config, progress=progress)
    except B2BPipelineRunError as exc:
        result = exc.result
        if result is not None:
            print(f"Pipeline failed: {result.error}", file=sys.stderr)
            print(f"Total time before failure: {format_duration(result.duration_seconds)}", file=sys.stderr)
            print(f"Manifest: {result.manifest_path}", file=sys.stderr)
        else:
            print(f"Pipeline failed: {exc}", file=sys.stderr)
        return 1
    except (FileExistsError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print("Pipeline completed.")
    print(f"Total time: {format_duration(result.duration_seconds)}")
    if result.stages:
        stage_times = ", ".join(f"{stage.name}={format_duration(stage.duration_seconds)}" for stage in result.stages)
        print(f"Stage times: {stage_times}")
    print(f"Run directory: {result.run_dir}")
    print(f"Manifest: {result.manifest_path}")
    article_outputs = result.outputs.get("generate_articles", {}) or result.outputs.get("generate_prompt_article", {})
    if isinstance(article_outputs, dict) and article_outputs.get("index"):
        print(f"Article index: {article_outputs['index']}")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the full sender/receiver PDF-to-article pipeline into one structured run folder."
    )
    parser.add_argument("--sender-pdf", required=True, type=Path, help="Sender context PDF path.")
    parser.add_argument("--receiver-pdf", required=True, type=Path, help="Receiver context PDF path.")
    parser.add_argument("--sender-id", required=True, help="Stable sender company id.")
    parser.add_argument("--receiver-id", required=True, help="Stable receiver company id.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/runs"), help="Root output directory for runs.")
    parser.add_argument("--run-id", default="", help="Optional run id. Defaults to UTC timestamp.")
    parser.add_argument("--force", action="store_true", help="Overwrite the exact run folder after safety checks.")
    parser.set_defaults(use_cache=True)
    parser.add_argument("--cache", dest="use_cache", action="store_true", help="Reuse compatible parsed/curated/matched artifacts from previous runs.")
    parser.add_argument("--no-cache", dest="use_cache", action="store_false", help="Disable cache reuse and rerun all pipeline stages.")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress messages and tqdm bars.")

    parser.add_argument("--ocr", action="store_true", help="Enable OCR for scanned PDFs.")
    parser.add_argument("--no-images", action="store_true", help="Skip image extraction.")
    parser.add_argument("--image-scale", type=float, default=2.0, help="Docling raster scale for extracted images.")
    parser.add_argument("--batch-size", type=int, default=25, help="Docling pages per batch. Use 0 for one pass.")
    parser.add_argument("--sender-pages", default=None, help="Optional sender page/range selection, e.g. 1-20,25.")
    parser.add_argument("--receiver-pages", default=None, help="Optional receiver page/range selection, e.g. 1-80,120.")
    parser.set_defaults(vlm=True)
    parser.add_argument("--vlm", dest="vlm", action="store_true", help="Caption/classify extracted images with local VLM. Enabled by default.")
    parser.add_argument("--no-vlm", dest="vlm", action="store_false", help="Skip local VLM image captioning/classification.")
    parser.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL, help="Hugging Face vision-language model.")
    parser.add_argument("--vlm-classifier-model", default=DEFAULT_VLM_CLASSIFIER_MODEL, help="Hugging Face image classifier model.")
    parser.add_argument("--vlm-no-classifier", action="store_true", help="Caption only; skip zero-shot classification.")
    parser.add_argument("--vlm-max-images", type=int, default=None, help="Maximum extracted images to enrich with VLM.")
    parser.add_argument("--vlm-device", default="auto", help="VLM device: auto, cpu, cuda, cuda:0, or CUDA device index.")
    parser.add_argument("--vlm-no-fp16", action="store_true", help="Disable fp16 VLM weights on CUDA.")

    parser.add_argument("--max-evidence-per-section", type=int, default=20, help="Curated evidence records per section.")
    parser.add_argument("--max-assets", type=int, default=24, help="Curated visual assets per profile.")
    parser.add_argument("--max-evidence-per-pack", type=int, default=4, help="Evidence records per side per opportunity pack.")
    parser.add_argument("--max-assets-per-role", type=int, default=4, help="Visual assets per company in opportunity prompt.")
    parser.add_argument("--candidate-count", type=int, default=10, help="Number of evidence packs sent to opportunity generator.")

    parser.add_argument("--opportunity-provider", choices=("mock", "unsloth"), default="unsloth")
    parser.add_argument("--article-provider", choices=("mock", "unsloth"), default="unsloth")
    parser.add_argument("--base-url", default=DEFAULT_UNSLOTH_BASE_URL, help="OpenAI-compatible Unsloth base URL.")
    parser.add_argument("--model", default=DEFAULT_UNSLOTH_MODEL, help="Unsloth model id.")
    parser.add_argument("--api-key-env", default=DEFAULT_UNSLOTH_API_KEY_ENV, help="Environment variable containing API key.")
    parser.add_argument("--timeout", type=float, default=600.0, help="LLM request timeout in seconds.")
    parser.add_argument("--opportunity-temperature", type=float, default=0.1, help="Opportunity generation temperature.")
    parser.add_argument("--article-temperature", type=float, default=0.2, help="Article generation temperature.")
    parser.add_argument(
        "--opportunity-max-completion-tokens",
        type=int,
        default=DEFAULT_MAX_COMPLETION_TOKENS,
        help="Maximum completion tokens for opportunity generation.",
    )
    parser.add_argument(
        "--article-max-completion-tokens",
        type=int,
        default=DEFAULT_ARTICLE_MAX_COMPLETION_TOKENS,
        help="Maximum completion tokens per generated article.",
    )

    parser.add_argument("--template-id", default=DEFAULT_TEMPLATE_ID, help="Article layout template id.")
    parser.add_argument("--headline-max-words", type=int, default=12, help="Maximum words in article headline.")
    parser.add_argument("--subheadline-max-words", type=int, default=24, help="Maximum words in article subheadline.")
    parser.add_argument("--body-max-words", type=int, default=350, help="Maximum total words across article body blocks.")
    parser.add_argument("--body-block-count", type=int, default=3, help="Number of article body blocks.")
    parser.add_argument("--selling-point-count", type=int, default=3, help="Number of receiver-focused selling point bullets.")
    parser.add_argument("--selling-point-max-words", type=int, default=18, help="Maximum words per selling point bullet.")
    parser.add_argument("--pull-quote-max-words", type=int, default=18, help="Maximum words in pull quote.")
    parser.add_argument("--cta-max-words", type=int, default=12, help="Maximum words in CTA.")
    parser.add_argument("--required-asset-count", type=int, default=3, help="Minimum article assets to include when available.")
    parser.add_argument("--additional-image-count", type=int, default=1, help="Supporting images to include beyond logos when available.")
    parser.add_argument("--asset-catalog-limit", type=int, default=20, help="Maximum combined sender/receiver assets in images/top_assets.json.")
    parser.add_argument(
        "--asset-catalog-provider",
        choices=("auto", "deterministic", "unsloth"),
        default="auto",
        help="Provider for ranking supporting assets in images/top_assets.json. Auto uses Unsloth when opportunity provider is Unsloth.",
    )
    parser.add_argument("--asset-catalog-timeout", type=float, default=120.0, help="LLM timeout in seconds for asset catalog ranking.")
    parser.add_argument("--asset-catalog-temperature", type=float, default=0.0, help="LLM temperature for asset catalog ranking.")
    parser.add_argument(
        "--asset-catalog-max-completion-tokens",
        type=int,
        default=2048,
        help="Maximum completion tokens for asset catalog ranking.",
    )
    prompt_group = parser.add_mutually_exclusive_group()
    prompt_group.add_argument(
        "--article-prompt",
        default="",
        help="Human article brief. When set, the pipeline skips opportunity mapping and writes one tailored article.",
    )
    prompt_group.add_argument(
        "--article-prompt-file",
        type=Path,
        default=None,
        help="Path to a text file containing the human article brief.",
    )
    parser.add_argument(
        "--prompt-evidence-count",
        type=int,
        default=4,
        help="Evidence records per side selected for human-prompt article generation.",
    )
    parser.add_argument("--rank", action="append", type=int, default=None, help="Generate only this topic rank. Repeatable.")
    parser.add_argument("--topic-id", action="append", default=None, help="Generate only this topic id. Repeatable.")
    parser.add_argument("--top-n", type=int, default=None, help="Generate top N ranked topics.")
    parser.add_argument("--all-articles", action="store_true", help="Generate articles for all opportunity topics.")
    parser.set_defaults(write_prompts=True)
    parser.add_argument("--write-prompts", dest="write_prompts", action="store_true", help="Write opportunity/article prompts.")
    parser.add_argument("--no-write-prompts", dest="write_prompts", action="store_false", help="Do not write prompt files.")
    return parser.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> PipelineRunConfig:
    article_prompt = str(args.article_prompt or "")
    if args.article_prompt_file is not None:
        article_prompt = args.article_prompt_file.read_text(encoding="utf-8").strip()
    return PipelineRunConfig(
        sender_pdf=args.sender_pdf,
        receiver_pdf=args.receiver_pdf,
        sender_id=args.sender_id,
        receiver_id=args.receiver_id,
        out_dir=args.out_dir,
        run_id=args.run_id,
        force=args.force,
        use_cache=args.use_cache,
        ocr=args.ocr,
        extract_images=not args.no_images,
        image_scale=args.image_scale,
        batch_size=args.batch_size,
        sender_pages=args.sender_pages,
        receiver_pages=args.receiver_pages,
        vlm=args.vlm,
        vlm_model=args.vlm_model,
        vlm_classifier_model=args.vlm_classifier_model,
        vlm_no_classifier=args.vlm_no_classifier,
        vlm_max_images=args.vlm_max_images,
        vlm_device=args.vlm_device,
        vlm_use_fp16=not args.vlm_no_fp16,
        max_evidence_per_section=args.max_evidence_per_section,
        max_assets=args.max_assets,
        opportunity_provider=args.opportunity_provider,
        article_provider=args.article_provider,
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
        timeout=args.timeout,
        opportunity_temperature=args.opportunity_temperature,
        article_temperature=args.article_temperature,
        opportunity_max_completion_tokens=args.opportunity_max_completion_tokens,
        article_max_completion_tokens=args.article_max_completion_tokens,
        max_evidence_per_pack=args.max_evidence_per_pack,
        max_assets_per_role=args.max_assets_per_role,
        candidate_count=args.candidate_count,
        template_id=args.template_id,
        headline_max_words=args.headline_max_words,
        subheadline_max_words=args.subheadline_max_words,
        body_block_count=args.body_block_count,
        body_max_words=args.body_max_words,
        selling_point_count=args.selling_point_count,
        selling_point_max_words=args.selling_point_max_words,
        pull_quote_max_words=args.pull_quote_max_words,
        cta_max_words=args.cta_max_words,
        required_asset_count=args.required_asset_count,
        additional_image_count=args.additional_image_count,
        asset_catalog_limit=args.asset_catalog_limit,
        asset_catalog_provider=args.asset_catalog_provider,
        asset_catalog_timeout=args.asset_catalog_timeout,
        asset_catalog_temperature=args.asset_catalog_temperature,
        asset_catalog_max_completion_tokens=args.asset_catalog_max_completion_tokens,
        topic_ids=tuple(args.topic_id or ()),
        ranks=tuple(args.rank or ()),
        top_n=args.top_n,
        all_articles=args.all_articles,
        article_prompt=article_prompt,
        prompt_evidence_count=args.prompt_evidence_count,
        write_prompts=args.write_prompts,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    raise SystemExit(main())
