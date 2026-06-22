from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.receiver_intelligence_enricher import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    LocalLlmEnrichmentError,
    build_receiver_prompt,
    build_receiver_prompt_payload,
    enrich_receiver_intelligence_from_file,
    write_receiver_intelligence,
)


def main() -> int:
    args = parse_args()
    if args.write_prompt:
        write_prompt(args)

    try:
        intelligence = enrich_receiver_intelligence_from_file(
            args.curated_json,
            provider=args.provider,
            model=args.model,
            ollama_url=args.ollama_url,
            max_evidence_per_section=args.max_evidence_per_section,
            max_assets=args.max_assets,
            timeout=args.timeout,
            temperature=args.temperature,
            num_ctx=args.num_ctx,
        )
    except (LocalLlmEnrichmentError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    output_dir = args.output_dir or default_output_dir(args.out_dir, intelligence.company_id, intelligence.source_pdf)
    json_path, markdown_path = write_receiver_intelligence(intelligence, output_dir)
    print(
        f"Generated receiver intelligence with {len(intelligence.source_evidence_ids)} evidence reference(s), "
        f"{len(intelligence.recommended_assets)} asset recommendation(s)."
    )
    if intelligence.warnings:
        print("Warnings:")
        for warning in intelligence.warnings:
            print(f"- {warning}")
    print(f"JSON: {json_path}")
    print(f"Markdown: {markdown_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Enrich curated receiver evidence into structured receiver intelligence.")
    parser.add_argument("--curated-json", required=True, type=Path, help="Curated receiver profile JSON.")
    parser.add_argument("--provider", choices=("mock", "ollama"), default="mock", help="Local LLM provider.")
    parser.add_argument("--model", default=DEFAULT_OLLAMA_MODEL, help="Ollama model name.")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL, help="Ollama base URL.")
    parser.add_argument("--timeout", type=float, default=180.0, help="Ollama request timeout in seconds.")
    parser.add_argument("--temperature", type=float, default=0.0, help="LLM temperature.")
    parser.add_argument("--num-ctx", type=int, default=32768, help="Ollama context window option.")
    parser.add_argument(
        "--max-evidence-per-section",
        type=int,
        default=8,
        help="Maximum curated evidence records included per section in the LLM prompt.",
    )
    parser.add_argument("--max-assets", type=int, default=8, help="Maximum curated visual assets included in the LLM prompt.")
    parser.add_argument("--write-prompt", type=Path, default=None, help="Optional path to write the exact LLM prompt.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/enriched/receivers"), help="Root output directory.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Exact output directory.")
    return parser.parse_args()


def write_prompt(args: argparse.Namespace) -> None:
    curated_profile = json.loads(args.curated_json.read_text(encoding="utf-8"))
    payload = build_receiver_prompt_payload(
        curated_profile,
        max_evidence_per_section=args.max_evidence_per_section,
        max_assets=args.max_assets,
    )
    prompt = build_receiver_prompt(payload)
    args.write_prompt.parent.mkdir(parents=True, exist_ok=True)
    args.write_prompt.write_text(prompt, encoding="utf-8")


def default_output_dir(root_dir: Path, company_id: str, source_pdf: str) -> Path:
    source_stem = slugify(Path(source_pdf).stem or "document")
    return root_dir / slugify(company_id) / source_stem


def slugify(value: str, *, max_length: int = 96) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    slug = re.sub(r"-+", "-", slug)
    return slug[:max_length].strip("-") or "item"


if __name__ == "__main__":
    raise SystemExit(main())
