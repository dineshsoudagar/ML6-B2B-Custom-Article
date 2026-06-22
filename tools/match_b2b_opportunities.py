from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.b2b_opportunity_matcher import (
    DEFAULT_MAX_COMPLETION_TOKENS,
    DEFAULT_UNSLOTH_API_KEY_ENV,
    DEFAULT_UNSLOTH_BASE_URL,
    DEFAULT_UNSLOTH_MODEL,
    B2BOpportunityError,
    build_evidence_packs,
    build_pair_prompt,
    build_pair_prompt_payload,
    match_b2b_opportunities_from_files,
    write_pair_opportunity_report,
)


def main() -> int:
    args = parse_args()
    if args.write_prompt:
        write_prompt(args)

    try:
        report = match_b2b_opportunities_from_files(
            sender_curated_path=args.sender_curated,
            receiver_curated_path=args.receiver_curated,
            provider=args.provider,
            base_url=args.base_url,
            model=args.model,
            api_key_env=args.api_key_env,
            max_evidence_per_pack=args.max_evidence_per_pack,
            max_assets_per_role=args.max_assets_per_role,
            candidate_count=args.candidate_count,
            timeout=args.timeout,
            temperature=args.temperature,
            max_completion_tokens=args.max_completion_tokens,
        )
    except (B2BOpportunityError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    output_dir = args.output_dir or default_output_dir(args.out_dir, report.sender_id, report.receiver_id)
    json_path, markdown_path = write_pair_opportunity_report(report, output_dir)
    default_prompt_path = output_dir / "prompt.txt"
    if not args.write_prompt:
        write_prompt(args, output_path=default_prompt_path)

    print(
        f"Generated {len(report.opportunity_topics)} B2B opportunity topic(s); "
        f"{sum(1 for topic in report.opportunity_topics if topic.selected_for_article)} selected for article generation."
    )
    if report.warnings:
        print("Warnings:")
        for warning in report.warnings:
            print(f"- {warning}")
    print(f"JSON: {json_path}")
    print(f"Markdown: {markdown_path}")
    print(f"Prompt: {args.write_prompt or default_prompt_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Match sender and receiver curated profiles into B2B opportunity topics.")
    parser.add_argument("--sender-curated", required=True, type=Path, help="Curated sender profile JSON.")
    parser.add_argument("--receiver-curated", required=True, type=Path, help="Curated receiver profile JSON.")
    parser.add_argument("--provider", choices=("mock", "unsloth"), default="mock", help="Opportunity synthesis provider.")
    parser.add_argument("--base-url", default=DEFAULT_UNSLOTH_BASE_URL, help="OpenAI-compatible Unsloth base URL.")
    parser.add_argument("--model", default=DEFAULT_UNSLOTH_MODEL, help="Unsloth model id.")
    parser.add_argument("--api-key-env", default=DEFAULT_UNSLOTH_API_KEY_ENV, help="Environment variable containing API key.")
    parser.add_argument("--timeout", type=float, default=600.0, help="LLM request timeout in seconds.")
    parser.add_argument("--temperature", type=float, default=0.1, help="LLM temperature.")
    parser.add_argument("--max-completion-tokens", type=int, default=DEFAULT_MAX_COMPLETION_TOKENS, help="Maximum LLM completion tokens.")
    parser.add_argument("--max-evidence-per-pack", type=int, default=4, help="Evidence records per side per evidence pack.")
    parser.add_argument("--max-assets-per-role", type=int, default=4, help="Visual assets per company included in the prompt.")
    parser.add_argument("--candidate-count", type=int, default=10, help="Number of deterministic evidence packs sent to the LLM.")
    parser.add_argument("--write-prompt", type=Path, default=None, help="Optional exact prompt output path.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/matched"), help="Root output directory.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Exact output directory.")
    return parser.parse_args()


def write_prompt(args: argparse.Namespace, output_path: Path | None = None) -> None:
    sender_profile = json.loads(args.sender_curated.read_text(encoding="utf-8"))
    receiver_profile = json.loads(args.receiver_curated.read_text(encoding="utf-8"))
    evidence_packs = build_evidence_packs(
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        max_evidence_per_pack=args.max_evidence_per_pack,
        candidate_count=args.candidate_count,
    )
    payload = build_pair_prompt_payload(
        sender_profile=sender_profile,
        receiver_profile=receiver_profile,
        evidence_packs=evidence_packs,
        max_assets_per_role=args.max_assets_per_role,
    )
    prompt = build_pair_prompt(payload)
    path = output_path or args.write_prompt
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(prompt, encoding="utf-8")


def default_output_dir(root_dir: Path, sender_id: str, receiver_id: str) -> Path:
    return root_dir / f"{slugify(sender_id)}-{slugify(receiver_id)}"


def slugify(value: str, *, max_length: int = 96) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    slug = re.sub(r"-+", "-", slug)
    return slug[:max_length].strip("-") or "item"


if __name__ == "__main__":
    raise SystemExit(main())
