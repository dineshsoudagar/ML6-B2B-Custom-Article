from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.schemas.b2b_article import ArticleLayoutConstraints
from app.services.b2b_article_generator import (
    DEFAULT_ARTICLE_MAX_COMPLETION_TOKENS,
    DEFAULT_TEMPLATE_ID,
    B2BArticleGenerationError,
    build_article_prompt_payload,
    generate_articles_from_files,
    select_opportunity_topics,
    write_article_index,
    write_article_prompt,
    write_generated_article,
)
from app.services.b2b_opportunity_matcher import (
    DEFAULT_UNSLOTH_API_KEY_ENV,
    DEFAULT_UNSLOTH_BASE_URL,
    DEFAULT_UNSLOTH_MODEL,
)
from app.services.progress import ProgressReporter, progress_iter


def main() -> int:
    args = parse_args()
    progress = ProgressReporter(enabled=not args.quiet)
    output_dir = args.output_dir or default_output_dir(args.out_dir, args.opportunity_map)

    try:
        progress.step(f"Generating article JSON with provider={args.provider}")
        articles = generate_articles_from_files(
            opportunity_map_path=args.opportunity_map,
            sender_curated_path=args.sender_curated,
            receiver_curated_path=args.receiver_curated,
            provider=args.provider,
            base_url=args.base_url,
            model=args.model,
            api_key_env=args.api_key_env,
            template_id=args.template_id,
            constraints=constraints_from_args(args),
            topic_ids=tuple(args.topic_id or ()),
            ranks=tuple(args.rank or ()),
            top_n=args.top_n,
            all_topics=args.all,
            timeout=args.timeout,
            temperature=args.temperature,
            max_completion_tokens=args.max_completion_tokens,
            prompt_output_dir=output_dir if args.write_prompts else None,
            progress=progress,
        )
    except (B2BArticleGenerationError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    progress.step(f"Writing {len(articles)} article artifact set(s).")
    paths = [
        write_generated_article(article, output_dir)
        for article in progress_iter(progress, articles, desc="Writing article files", total=len(articles), unit="article")
    ]
    index_path = write_article_index(articles, output_dir)

    print(f"Generated {len(articles)} article JSON file(s).")
    warning_count = sum(len(article.warnings) for article in articles)
    if warning_count:
        print(f"Warnings: {warning_count}")
    for json_path, markdown_path in paths:
        print(f"JSON: {json_path}")
        print(f"Markdown: {markdown_path}")
    print(f"Index: {index_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate layout-ready article JSON from selected B2B opportunity topics.")
    parser.add_argument("--opportunity-map", required=True, type=Path, help="Pair opportunity map JSON.")
    parser.add_argument("--sender-curated", required=True, type=Path, help="Curated sender profile JSON.")
    parser.add_argument("--receiver-curated", required=True, type=Path, help="Curated receiver profile JSON.")
    parser.add_argument("--provider", choices=("mock", "unsloth"), default="mock", help="Article generation provider.")
    parser.add_argument("--base-url", default=DEFAULT_UNSLOTH_BASE_URL, help="OpenAI-compatible Unsloth base URL.")
    parser.add_argument("--model", default=DEFAULT_UNSLOTH_MODEL, help="Unsloth model id.")
    parser.add_argument("--api-key-env", default=DEFAULT_UNSLOTH_API_KEY_ENV, help="Environment variable containing API key.")
    parser.add_argument("--timeout", type=float, default=600.0, help="LLM request timeout in seconds.")
    parser.add_argument("--temperature", type=float, default=0.2, help="LLM temperature.")
    parser.add_argument(
        "--max-completion-tokens",
        type=int,
        default=DEFAULT_ARTICLE_MAX_COMPLETION_TOKENS,
        help="Maximum LLM completion tokens per article.",
    )
    parser.add_argument("--template-id", default=DEFAULT_TEMPLATE_ID, help="Article layout template id.")
    parser.add_argument("--headline-max-words", type=int, default=12, help="Maximum words in article headline.")
    parser.add_argument("--subheadline-max-words", type=int, default=24, help="Maximum words in article subheadline.")
    parser.add_argument("--body-max-words", type=int, default=350, help="Maximum total words across article body blocks.")
    parser.add_argument("--body-block-count", type=int, default=3, help="Number of body blocks in the article.")
    parser.add_argument("--selling-point-count", type=int, default=3, help="Number of receiver-focused selling point bullets.")
    parser.add_argument("--selling-point-max-words", type=int, default=18, help="Maximum words per selling point bullet.")
    parser.add_argument("--pull-quote-max-words", type=int, default=18, help="Maximum words in pull quote.")
    parser.add_argument("--cta-max-words", type=int, default=12, help="Maximum words in CTA.")
    parser.add_argument("--required-asset-count", type=int, default=3, help="Minimum article assets to include when available.")
    parser.add_argument("--additional-image-count", type=int, default=1, help="Supporting images to include beyond logos when available.")
    parser.add_argument("--topic-id", action="append", default=None, help="Generate only this topic_id. Repeatable.")
    parser.add_argument("--rank", action="append", type=int, default=None, help="Generate only this topic rank. Repeatable.")
    parser.add_argument("--top-n", type=int, default=None, help="Generate the top N ranked topics.")
    parser.add_argument("--all", action="store_true", help="Generate articles for all opportunity topics.")
    parser.add_argument("--write-prompts", action="store_true", help="Write per-topic Unsloth prompts beside outputs.")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress messages and tqdm bars.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/articles"), help="Root output directory.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Exact output directory.")
    return parser.parse_args()


def write_prompts(args: argparse.Namespace, output_dir: Path, *, progress: ProgressReporter | None = None) -> None:
    opportunity_map = json.loads(args.opportunity_map.read_text(encoding="utf-8"))
    sender_profile = json.loads(args.sender_curated.read_text(encoding="utf-8"))
    receiver_profile = json.loads(args.receiver_curated.read_text(encoding="utf-8"))
    topics = select_opportunity_topics(
        opportunity_map,
        topic_ids=tuple(args.topic_id or ()),
        ranks=tuple(args.rank or ()),
        top_n=args.top_n,
        all_topics=args.all,
    )
    constraints = constraints_from_args(args)
    for topic in progress_iter(progress, topics, desc="Writing article prompts", total=len(topics), unit="prompt"):
        payload = build_article_prompt_payload(
            opportunity_map=opportunity_map,
            sender_profile=sender_profile,
            receiver_profile=receiver_profile,
            topic=topic,
            constraints=constraints,
        )
        write_article_prompt(payload, output_dir)


def default_output_dir(root_dir: Path, opportunity_map_path: Path) -> Path:
    stem = opportunity_map_path.stem
    stem = re.sub(r"_opportunity_map$", "", stem)
    return root_dir / slugify(stem.replace("_", "-"))


def constraints_from_args(args: argparse.Namespace) -> ArticleLayoutConstraints:
    return ArticleLayoutConstraints(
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
    )


def slugify(value: str, *, max_length: int = 96) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    slug = re.sub(r"-+", "-", slug)
    return slug[:max_length].strip("-") or "item"


if __name__ == "__main__":
    raise SystemExit(main())
