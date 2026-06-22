from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.company_context_curator import curate_company_context_from_file, write_curated_profile


def main() -> int:
    args = parse_args()
    profile = curate_company_context_from_file(
        args.parsed_json,
        max_evidence_per_section=args.max_evidence_per_section,
        max_assets=args.max_assets,
    )
    output_dir = args.output_dir or default_output_dir(args.out_dir, profile.company_id, profile.role, profile.source_pdf)
    json_path, markdown_path = write_curated_profile(profile, output_dir)

    print(
        f"Curated {profile.role} profile with {len(profile.evidence)} evidence record(s) "
        f"and {len(profile.visual_assets)} visual asset(s)."
    )
    if profile.warnings:
        print("Warnings:")
        for warning in profile.warnings:
            print(f"- {warning}")
    print(f"JSON: {json_path}")
    print(f"Markdown: {markdown_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Curate parsed PDF evidence into a structured company profile artifact.")
    parser.add_argument("--parsed-json", required=True, type=Path, help="Parsed PDF JSON artifact.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/curated"),
        help="Root output directory. Ignored when --output-dir is provided.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Exact output directory for the curated JSON/Markdown files.",
    )
    parser.add_argument(
        "--max-evidence-per-section",
        type=int,
        default=20,
        help="Maximum evidence records selected for each role-specific section.",
    )
    parser.add_argument("--max-assets", type=int, default=24, help="Maximum visual assets selected for the profile.")
    return parser.parse_args()


def default_output_dir(root_dir: Path, company_id: str, role: str, source_pdf: str) -> Path:
    plural_role = "senders" if role == "sender" else "receivers"
    source_stem = slugify(Path(source_pdf).stem or "document")
    return root_dir / plural_role / slugify(company_id) / source_stem


def slugify(value: str, *, max_length: int = 96) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    slug = re.sub(r"-+", "-", slug)
    return slug[:max_length].strip("-") or "item"


if __name__ == "__main__":
    raise SystemExit(main())
