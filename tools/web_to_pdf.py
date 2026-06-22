from __future__ import annotations

import argparse
from pathlib import Path

from app.schemas.web_context import CompanyRole
from app.services.web_scraper import crawl_company_website


def main() -> int:
    args = parse_args()
    output_path = args.out
    assets_dir = output_path.parent / "assets" / args.company_id

    try:
        from app.services.context_pdf_builder import build_context_pdf
    except ImportError as exc:
        raise SystemExit("Missing PDF dependencies. Install them with: python -m pip install -r requirements.txt") from exc

    context = crawl_company_website(
        root_url=args.url,
        company_id=args.company_id,
        role=args.role,
        assets_dir=assets_dir,
        max_pages=args.max_pages,
        max_images=args.max_images,
        timeout=args.timeout,
    )
    build_context_pdf(context, output_path)

    print(
        f"Created {output_path} from {len(context.pages)} crawled page(s) "
        f"and {len(context.images)} downloaded image(s)."
    )
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape a public company website and generate a PDF context file for upload testing."
    )
    parser.add_argument("--url", required=True, help="Root company URL to crawl.")
    parser.add_argument("--company-id", required=True, help="Stable company identifier.")
    parser.add_argument("--role", required=True, choices=("sender", "receiver"), type=parse_role)
    parser.add_argument("--out", required=True, type=Path, help="Output PDF path.")
    parser.add_argument("--max-pages", type=int, default=100, help="Maximum same-domain HTML pages to crawl.")
    parser.add_argument("--max-images", type=int, default=100, help="Maximum supported images to download and embed.")
    parser.add_argument("--timeout", type=float, default=10.0, help="Request timeout in seconds.")
    return parser.parse_args()


def parse_role(value: str) -> CompanyRole:
    if value not in {"sender", "receiver"}:
        raise argparse.ArgumentTypeError("role must be sender or receiver")
    return value


if __name__ == "__main__":
    raise SystemExit(main())
