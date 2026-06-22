from __future__ import annotations

import argparse
import re
import shutil
from dataclasses import replace
from pathlib import Path

from app.schemas.pdf_context import CompanyRole
from app.services.docling_pdf_parser import (
    PdfParserDependencyError,
    parse_pdf_with_docling_batched,
    write_parsed_document,
)
from app.services.vlm_image_parser import (
    DEFAULT_VLM_CLASSIFIER_MODEL,
    DEFAULT_VLM_MODEL,
    VlmDependencyError,
    enrich_images_with_vlm,
)
from app.services.progress import ProgressReporter
from app.services.visual_asset_catalog import write_parsed_image_catalog


def run_parser_cli(
    *,
    default_role: CompanyRole | None,
    default_out_dir: Path,
    description: str,
) -> int:
    args = parse_args(default_role=default_role, default_out_dir=default_out_dir, description=description)
    role = args.role if default_role is None else default_role
    progress = ProgressReporter(enabled=not args.quiet)
    document_dir = parsed_document_dir(args.out_dir, company_id=args.company_id, pdf_path=args.pdf)
    image_out_dir = document_dir / "images"
    if not args.no_clean:
        progress.step(f"Resetting output folder: {document_dir}")
        reset_output_dir(document_dir)

    try:
        progress.step(f"Parsing {role} PDF: {args.pdf}")
        parsed_document = parse_pdf_with_docling_batched(
            pdf_path=args.pdf,
            company_id=args.company_id,
            role=role,
            do_ocr=args.ocr,
            extract_images=not args.no_images,
            image_output_dir=image_out_dir,
            image_scale=args.image_scale,
            batch_size=args.batch_size,
            pages=args.pages,
            progress=progress,
        )
    except (PdfParserDependencyError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc

    if args.vlm:
        try:
            progress.step(f"Enriching images with VLM on device={args.vlm_device}")
            enriched_images = enrich_images_with_vlm(
                parsed_document.images,
                model_name=args.vlm_model,
                classifier_model_name=None if args.vlm_no_classifier else args.vlm_classifier_model,
                max_images=args.vlm_max_images,
                device=args.vlm_device,
                use_fp16=not args.vlm_no_fp16,
                progress=progress,
            )
        except VlmDependencyError as exc:
            raise SystemExit(str(exc)) from exc
        parsed_document = replace(parsed_document, images=enriched_images)

    progress.step(f"Writing parsed artifacts to {document_dir}")
    json_path, markdown_path = write_parsed_document(parsed_document, document_dir)
    images_json_path = write_parsed_image_catalog(parsed_document.images, document_dir / "images.json", role=role)
    print(
        f"Parsed {role} PDF into {len(parsed_document.chunks)} chunk(s), "
        f"{len(parsed_document.images)} image record(s)."
    )
    if args.vlm:
        enriched_count = sum(1 for image in parsed_document.images if image.classification_source == "vlm")
        devices = sorted(
            {
                str((image.metadata or {}).get("vlm_device"))
                for image in parsed_document.images
                if (image.metadata or {}).get("vlm_device")
            }
        )
        device_text = f" on {', '.join(devices)}" if devices else ""
        print(f"VLM-enriched images: {enriched_count}{device_text}")
    print(f"JSON: {json_path}")
    print(f"Markdown: {markdown_path}")
    print(f"Image catalog: {images_json_path}")
    print(f"Images: {image_out_dir}")
    return 0


def parse_args(*, default_role: CompanyRole | None, default_out_dir: Path, description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--pdf", required=True, type=Path, help="Context PDF path.")
    parser.add_argument("--company-id", required=True, help="Stable company identifier.")
    if default_role is None:
        parser.add_argument("--role", required=True, choices=("sender", "receiver"), help="Company role for this PDF.")
    parser.add_argument("--ocr", action="store_true", help="Enable OCR for scanned PDFs. May download OCR models.")
    parser.add_argument("--no-images", action="store_true", help="Skip picture image extraction.")
    parser.add_argument(
        "--image-scale",
        type=float,
        default=2.0,
        help="Docling raster scale for extracted pictures. Higher values improve VLM input but use more memory.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=25,
        help="Maximum pages per Docling batch. Use 0 to parse the PDF in one pass.",
    )
    parser.add_argument(
        "--pages",
        default=None,
        help="Optional 1-based pages/ranges to parse, for example 1-25,40,45-60.",
    )
    parser.set_defaults(vlm=True)
    parser.add_argument("--vlm", dest="vlm", action="store_true", help="Caption/classify extracted images with a local VLM. Enabled by default.")
    parser.add_argument("--no-vlm", dest="vlm", action="store_false", help="Skip local VLM image captioning/classification.")
    parser.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL, help="Hugging Face image-to-text model name.")
    parser.add_argument(
        "--vlm-classifier-model",
        default=DEFAULT_VLM_CLASSIFIER_MODEL,
        help="Hugging Face zero-shot image classifier model name.",
    )
    parser.add_argument("--vlm-no-classifier", action="store_true", help="Only generate captions; skip zero-shot classification.")
    parser.add_argument("--vlm-max-images", type=int, default=None, help="Maximum number of extracted images to VLM-enrich.")
    parser.add_argument(
        "--vlm-device",
        default="auto",
        help="VLM device: auto, cpu, cuda, cuda:0, or a CUDA device index. Default uses CUDA when available.",
    )
    parser.add_argument("--vlm-no-fp16", action="store_true", help="Disable float16 VLM weights on CUDA.")
    parser.add_argument("--no-clean", action="store_true", help="Do not clear the per-PDF output folder before parsing.")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress messages and tqdm bars.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_out_dir,
        help="Root directory where per-company/per-PDF parsed artifacts are written.",
    )
    return parser.parse_args()


def parsed_document_dir(root_dir: Path, *, company_id: str, pdf_path: Path) -> Path:
    return root_dir / slugify(company_id) / slugify(pdf_path.stem)


def reset_output_dir(document_dir: Path) -> None:
    resolved = document_dir.resolve()
    parsed_root = (Path.cwd() / "data" / "parsed").resolve()
    if resolved != parsed_root and parsed_root not in resolved.parents:
        raise RuntimeError(f"Refusing to clean unexpected output directory: {document_dir}")
    if resolved.exists():
        shutil.rmtree(resolved)
    resolved.mkdir(parents=True, exist_ok=True)


def slugify(value: str, *, max_length: int = 96) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    slug = re.sub(r"-+", "-", slug)
    return (slug[:max_length].strip("-") or "item")
