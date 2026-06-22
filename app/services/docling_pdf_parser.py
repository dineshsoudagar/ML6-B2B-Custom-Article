from __future__ import annotations

import hashlib
import json
import re
import tempfile
from base64 import b64decode
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from app.schemas.pdf_context import (
    ChunkKind,
    CompanyRole,
    ParsedPdfChunk,
    ParsedPdfDocument,
    ParsedPdfImage,
    SourceReference,
    now_utc,
)
from app.services.progress import ProgressReporter, progress_iter


class PdfParserDependencyError(RuntimeError):
    pass


def parse_pdf_with_docling(
    *,
    pdf_path: Path,
    company_id: str,
    role: CompanyRole,
    do_ocr: bool = False,
    extract_images: bool = True,
    image_output_dir: Path | None = None,
    image_scale: float = 2.0,
    source_pdf_name: str | None = None,
    page_number_map: dict[int, int] | None = None,
    item_index_offset: int = 0,
    document_converter: Any | None = None,
) -> ParsedPdfDocument:
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF does not exist: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a PDF file: {pdf_path}")

    source_pdf = source_pdf_name or pdf_path.name
    converter = document_converter or load_docling_converter(
        do_ocr=do_ocr,
        generate_picture_images=extract_images,
        image_scale=image_scale,
    )
    result = converter.convert(str(pdf_path))
    document = result.document
    markdown = export_markdown(document)
    raw_document = export_document_dict(document)

    chunks = build_chunks(
        raw_document=raw_document,
        markdown=markdown,
        source_pdf=source_pdf,
        company_id=company_id,
        role=role,
        page_number_map=page_number_map,
        item_index_offset=item_index_offset,
    )
    images = build_image_records(
        document=document,
        raw_document=raw_document,
        source_pdf=source_pdf,
        company_id=company_id,
        role=role,
        image_output_dir=image_output_dir,
        chunks=tuple(chunks),
        page_number_map=page_number_map,
        item_index_offset=item_index_offset,
    )

    return ParsedPdfDocument(
        company_id=company_id,
        role=role,
        source_pdf=source_pdf,
        parsed_at=now_utc(),
        markdown=markdown,
        chunks=tuple(chunks),
        images=tuple(images),
    )


def parse_pdf_with_docling_batched(
    *,
    pdf_path: Path,
    company_id: str,
    role: CompanyRole,
    do_ocr: bool = False,
    extract_images: bool = True,
    image_output_dir: Path | None = None,
    image_scale: float = 2.0,
    batch_size: int | None = 25,
    pages: str | None = None,
    progress: ProgressReporter | None = None,
) -> ParsedPdfDocument:
    if batch_size is not None and batch_size <= 0:
        batch_size = None

    selected_pages = selected_pdf_pages(pdf_path=pdf_path, pages=pages)
    if not selected_pages:
        raise ValueError("No PDF pages selected for parsing.")
    if progress is not None:
        progress.step(f"Docling selected {len(selected_pages)} page(s) from {pdf_path.name}.")

    should_batch = batch_size is not None and len(selected_pages) > batch_size
    has_page_filter = pages is not None and pages.strip()
    if not should_batch and not has_page_filter:
        if progress is not None:
            progress.step("Docling running in one pass.")
        return parse_pdf_with_docling(
            pdf_path=pdf_path,
            company_id=company_id,
            role=role,
            do_ocr=do_ocr,
            extract_images=extract_images,
            image_output_dir=image_output_dir,
            image_scale=image_scale,
        )

    parsed_documents: list[ParsedPdfDocument] = []
    index_offset = 0
    effective_batch_size = batch_size or len(selected_pages)
    page_batches = chunked(selected_pages, effective_batch_size)
    if progress is not None:
        progress.step(f"Docling running in {len(page_batches)} batch(es), batch_size={effective_batch_size}.")
    document_converter = load_docling_converter(
        do_ocr=do_ocr,
        generate_picture_images=extract_images,
        image_scale=image_scale,
    )

    with tempfile.TemporaryDirectory(prefix="docling_pdf_batches_") as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        for batch_number, page_batch in enumerate(
            progress_iter(progress, page_batches, desc=f"Docling {role} batches", total=len(page_batches), unit="batch"),
            start=1,
        ):
            batch_pdf = temp_dir / f"{slugify(pdf_path.stem)}_pages_{page_batch[0]}-{page_batch[-1]}_{batch_number:03d}.pdf"
            write_pdf_page_subset(source_pdf=pdf_path, page_numbers=page_batch, output_pdf=batch_pdf)
            page_number_map = {batch_page: original_page for batch_page, original_page in enumerate(page_batch, start=1)}
            parsed = parse_pdf_with_docling(
                pdf_path=batch_pdf,
                company_id=company_id,
                role=role,
                do_ocr=do_ocr,
                extract_images=extract_images,
                image_output_dir=image_output_dir,
                image_scale=image_scale,
                source_pdf_name=pdf_path.name,
                page_number_map=page_number_map,
                item_index_offset=index_offset,
                document_converter=document_converter,
            )
            parsed_documents.append(parsed)
            index_offset += max(len(parsed.chunks), len(parsed.images), 1) + 1000

    return merge_parsed_documents(
        documents=parsed_documents,
        company_id=company_id,
        role=role,
        source_pdf=pdf_path.name,
    )


def selected_pdf_pages(*, pdf_path: Path, pages: str | None = None) -> list[int]:
    total_pages = count_pdf_pages(pdf_path)
    if total_pages <= 0:
        raise ValueError(f"PDF has no pages: {pdf_path}")
    if pages is None or not pages.strip():
        return list(range(1, total_pages + 1))
    return parse_page_selection(pages, total_pages=total_pages)


def count_pdf_pages(pdf_path: Path) -> int:
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise PdfParserDependencyError(
            "pypdfium2 is required for batched/page-range parsing. Install project dependencies with: "
            "python -m pip install -r requirements.txt"
        ) from exc

    document = pdfium.PdfDocument(str(pdf_path))
    try:
        return len(document)
    finally:
        document.close()


def parse_page_selection(selection: str, *, total_pages: int) -> list[int]:
    pages: set[int] = set()
    for raw_part in selection.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            raw_start, raw_end = part.split("-", 1)
            start = int(raw_start.strip())
            end = int(raw_end.strip())
            if start > end:
                raise ValueError(f"Invalid descending page range: {part}")
            pages.update(range(start, end + 1))
        else:
            pages.add(int(part))

    invalid = sorted(page for page in pages if page < 1 or page > total_pages)
    if invalid:
        raise ValueError(f"Selected page(s) outside 1-{total_pages}: {invalid}")
    return sorted(pages)


def write_pdf_page_subset(*, source_pdf: Path, page_numbers: list[int], output_pdf: Path) -> None:
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise PdfParserDependencyError(
            "pypdfium2 is required for batched/page-range parsing. Install project dependencies with: "
            "python -m pip install -r requirements.txt"
        ) from exc

    source = pdfium.PdfDocument(str(source_pdf))
    subset = pdfium.PdfDocument.new()
    try:
        subset.import_pages(source, pages=[page_number - 1 for page_number in page_numbers])
        subset.save(str(output_pdf))
    finally:
        subset.close()
        source.close()


def chunked(values: list[int], size: int) -> list[list[int]]:
    return [values[index : index + size] for index in range(0, len(values), size)]


def merge_parsed_documents(
    *,
    documents: list[ParsedPdfDocument],
    company_id: str,
    role: CompanyRole,
    source_pdf: str,
) -> ParsedPdfDocument:
    if not documents:
        return ParsedPdfDocument(
            company_id=company_id,
            role=role,
            source_pdf=source_pdf,
            parsed_at=now_utc(),
            markdown="",
            chunks=(),
            images=(),
        )

    markdown_parts = [document.markdown.strip() for document in documents if document.markdown.strip()]
    chunks = tuple(chunk for document in documents for chunk in document.chunks)
    images = tuple(image for document in documents for image in document.images)
    return ParsedPdfDocument(
        company_id=company_id,
        role=role,
        source_pdf=source_pdf,
        parsed_at=now_utc(),
        markdown="\n\n".join(markdown_parts),
        chunks=chunks,
        images=images,
    )


def load_docling_converter(
    *,
    do_ocr: bool = False,
    generate_picture_images: bool = False,
    image_scale: float = 2.0,
) -> Any:
    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter
        from docling.document_converter import PdfFormatOption
    except ImportError as exc:
        raise PdfParserDependencyError(
            "Docling is not installed. Install project dependencies with: "
            "python -m pip install -r requirements.txt"
        ) from exc

    pipeline_options = PdfPipelineOptions()
    pipeline_options.do_ocr = do_ocr
    pipeline_options.generate_picture_images = generate_picture_images
    pipeline_options.images_scale = image_scale
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options),
        }
    )


def export_markdown(document: Any) -> str:
    if hasattr(document, "export_to_markdown"):
        return str(document.export_to_markdown())
    raise TypeError("Docling document does not expose export_to_markdown().")


def export_document_dict(document: Any) -> dict[str, Any]:
    if hasattr(document, "export_to_dict"):
        exported = document.export_to_dict()
        return exported if isinstance(exported, dict) else {}
    if hasattr(document, "model_dump"):
        exported = document.model_dump()
        return exported if isinstance(exported, dict) else {}
    if hasattr(document, "dict"):
        exported = document.dict()
        return exported if isinstance(exported, dict) else {}
    return {}


def build_chunks(
    *,
    raw_document: dict[str, Any],
    markdown: str,
    source_pdf: str,
    company_id: str,
    role: CompanyRole,
    page_number_map: dict[int, int] | None = None,
    item_index_offset: int = 0,
) -> list[ParsedPdfChunk]:
    chunks = chunks_from_docling_dict(
        raw_document=raw_document,
        source_pdf=source_pdf,
        company_id=company_id,
        role=role,
        page_number_map=page_number_map,
        item_index_offset=item_index_offset,
    )
    if chunks:
        return chunks
    return chunks_from_markdown(
        markdown=markdown,
        source_pdf=source_pdf,
        company_id=company_id,
        role=role,
        item_index_offset=item_index_offset,
    )


def chunks_from_docling_dict(
    *,
    raw_document: dict[str, Any],
    source_pdf: str,
    company_id: str,
    role: CompanyRole,
    page_number_map: dict[int, int] | None = None,
    item_index_offset: int = 0,
) -> list[ParsedPdfChunk]:
    chunks: list[ParsedPdfChunk] = []
    section_path: list[str] = []

    text_items = raw_document.get("texts", [])
    if not isinstance(text_items, list):
        return chunks

    for position, item in enumerate(text_items, start=1):
        index = item_index_offset + position
        if not isinstance(item, dict):
            continue
        text = clean_text(str(item.get("text", "") or item.get("orig", "")))
        if not text:
            continue

        kind = chunk_kind_from_label(str(item.get("label", "") or ""))
        if kind == "heading":
            section_path = update_section_path(section_path, text)

        source = source_reference_from_item(item, source_pdf=source_pdf, page_number_map=page_number_map)
        chunks.append(
            ParsedPdfChunk(
                chunk_id=stable_chunk_id(source_pdf, index, text),
                company_id=company_id,
                role=role,
                kind=kind,
                text=text,
                source=source,
                section_path=tuple(section_path),
                metadata=compact_metadata(item),
            )
        )

    return chunks


def chunks_from_markdown(
    *,
    markdown: str,
    source_pdf: str,
    company_id: str,
    role: CompanyRole,
    item_index_offset: int = 0,
) -> list[ParsedPdfChunk]:
    chunks: list[ParsedPdfChunk] = []
    section_path: list[str] = []

    for position, block in enumerate(markdown_blocks(markdown), start=1):
        index = item_index_offset + position
        text = clean_text(block)
        if not text:
            continue
        kind = chunk_kind_from_markdown_block(block)
        if kind == "heading":
            section_path = update_section_path(section_path, text.lstrip("# "))
        chunks.append(
            ParsedPdfChunk(
                chunk_id=stable_chunk_id(source_pdf, index, text),
                company_id=company_id,
                role=role,
                kind=kind,
                text=text,
                source=SourceReference(source_pdf=source_pdf),
                section_path=tuple(section_path),
                metadata={"source": "markdown_fallback"},
            )
        )

    return chunks


def build_image_records(
    *,
    document: Any | None = None,
    raw_document: dict[str, Any],
    source_pdf: str,
    company_id: str,
    role: CompanyRole,
    image_output_dir: Path | None = None,
    chunks: tuple[ParsedPdfChunk, ...] = (),
    page_number_map: dict[int, int] | None = None,
    item_index_offset: int = 0,
) -> list[ParsedPdfImage]:
    images: list[ParsedPdfImage] = []
    picture_items = raw_document.get("pictures", [])
    if not isinstance(picture_items, list):
        return images

    runtime_pictures = list(getattr(document, "pictures", []) or [])

    for position, item in enumerate(picture_items, start=1):
        index = item_index_offset + position
        if not isinstance(item, dict):
            continue
        source = source_reference_from_item(item, source_pdf=source_pdf, page_number_map=page_number_map)
        caption = clean_text(extract_caption(item))
        runtime_picture = runtime_pictures[position - 1] if position - 1 < len(runtime_pictures) else None
        image_path, image_size = save_runtime_picture_image(
            runtime_picture=runtime_picture,
            image_output_dir=image_output_dir,
            source_pdf=source_pdf,
            index=index,
        )
        nearby_text = nearby_text_for_source(chunks, source=source)
        description = describe_image(
            item=item,
            caption=caption,
            source=source,
            image_size=image_size,
            nearby_text=nearby_text,
        )
        metadata = compact_metadata(item)
        if nearby_text:
            metadata["nearby_text"] = nearby_text
        if image_path is not None:
            image_path = rename_raw_image_file(
                path=image_path,
                source=source,
                caption=caption,
                nearby_text=nearby_text,
                index=index,
            )
        images.append(
            ParsedPdfImage(
                image_id=stable_chunk_id(source_pdf, index, caption or "image"),
                company_id=company_id,
                role=role,
                source=source,
                path=image_path,
                caption=caption,
                description=description,
                asset_type="raw_extracted_image",
                width=image_size[0] if image_size else None,
                height=image_size[1] if image_size else None,
                metadata=metadata,
            )
        )
    return images


def save_runtime_picture_image(
    *,
    runtime_picture: Any,
    image_output_dir: Path | None,
    source_pdf: str,
    index: int,
) -> tuple[Path | None, tuple[int, int] | None]:
    if runtime_picture is None or image_output_dir is None:
        return None, None

    pil_image = runtime_picture_to_pil_image(runtime_picture)
    if pil_image is None:
        return None, None

    image_output_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = slugify(Path(source_pdf).stem) or "pdf"
    output_path = image_output_dir / f"{safe_stem}_raw-image_{index:03d}.png"
    image = pil_image.convert("RGBA") if pil_image.mode in {"RGBA", "LA", "P"} else pil_image.convert("RGB")
    image.save(output_path, format="PNG")
    return output_path, image.size


def runtime_picture_to_pil_image(runtime_picture: Any) -> Image.Image | None:
    image_ref = getattr(runtime_picture, "image", None)
    if image_ref is not None:
        uri = getattr(image_ref, "uri", None)
        image = image_from_data_uri(str(uri)) if uri else None
        if image is not None:
            return image

    if hasattr(runtime_picture, "get_image"):
        try:
            image = runtime_picture.get_image()
        except TypeError:
            image = None
        if isinstance(image, Image.Image):
            return image
    return None


def image_from_data_uri(uri: str) -> Image.Image | None:
    if not uri.startswith("data:image/"):
        return None
    _header, _, payload = uri.partition(",")
    if not payload:
        return None
    try:
        return Image.open(BytesIO(b64decode(payload)))
    except (ValueError, OSError, UnidentifiedImageError):
        return None


def describe_image(
    *,
    item: dict[str, Any],
    caption: str,
    source: SourceReference,
    image_size: tuple[int, int] | None,
    nearby_text: str,
) -> str:
    label = str(item.get("label", "") or "picture")
    parts: list[str] = []
    if caption:
        parts.append(f"Raw extracted image. PDF caption: {caption}")
    else:
        parts.append("Raw image extracted from the PDF. No VLM classification applied.")

    if source.page_number is not None:
        parts.append(f"Source page {source.page_number}.")
    if image_size is not None:
        parts.append(f"Image size {image_size[0]}x{image_size[1]} px.")
    if nearby_text:
        parts.append(f"Nearby text: {nearby_text}")
    if label:
        parts.append(f"Docling label: {label}.")
    return " ".join(parts)


def rename_raw_image_file(
    *,
    path: Path,
    source: SourceReference,
    caption: str,
    nearby_text: str,
    index: int,
) -> Path:
    page_prefix = f"p{source.page_number:03d}" if source.page_number is not None else "p000"
    label = caption or nearby_text or "raw-extracted-image"
    slug = slugify(label) or "raw-extracted-image"
    new_path = path.with_name(f"{page_prefix}_raw_{slug}_{index:03d}{path.suffix.lower() or '.png'}")
    if new_path == path:
        return path
    counter = 2
    while new_path.exists():
        new_path = path.with_name(f"{page_prefix}_raw_{slug}_{index:03d}_{counter}{path.suffix.lower() or '.png'}")
        counter += 1
    path.rename(new_path)
    return new_path


def nearby_text_for_source(chunks: tuple[ParsedPdfChunk, ...], *, source: SourceReference, window: int = 2) -> str:
    if source.page_number is None:
        return ""
    page_chunks = [chunk for chunk in chunks if chunk.source.page_number == source.page_number]
    if not page_chunks:
        return ""

    closest_index = 0
    if source.bbox is not None:
        image_y = (source.bbox[1] + source.bbox[3]) / 2
        distances = []
        for index, chunk in enumerate(page_chunks):
            if chunk.source.bbox is None:
                continue
            chunk_y = (chunk.source.bbox[1] + chunk.source.bbox[3]) / 2
            distances.append((abs(chunk_y - image_y), index))
        if distances:
            closest_index = min(distances)[1]

    start = max(0, closest_index - window)
    end = min(len(page_chunks), closest_index + window + 1)
    texts = [chunk.text for chunk in page_chunks[start:end] if chunk.text and not is_boilerplate_context_text(chunk.text)]
    return clean_text(" | ".join(texts))[:500]


def is_boilerplate_context_text(text: str) -> bool:
    normalized = clean_text(text).lower()
    if not normalized:
        return True
    if normalized in {"public", "confidential"}:
        return True
    if re.fullmatch(r"\d+", normalized):
        return True
    if "all rights reserved" in normalized or "©" in normalized or "copyright" in normalized:
        return True
    return False


def source_reference_from_item(
    item: dict[str, Any],
    *,
    source_pdf: str,
    page_number_map: dict[int, int] | None = None,
) -> SourceReference:
    provenance = item.get("prov")
    first_provenance = provenance[0] if isinstance(provenance, list) and provenance else {}
    page_number = first_provenance.get("page_no") if isinstance(first_provenance, dict) else None
    if isinstance(page_number, int) and page_number_map is not None:
        page_number = page_number_map.get(page_number, page_number)
    bbox = bbox_from_provenance(first_provenance) if isinstance(first_provenance, dict) else None
    return SourceReference(
        source_pdf=source_pdf,
        page_number=page_number if isinstance(page_number, int) else None,
        bbox=bbox,
    )


def bbox_from_provenance(provenance: dict[str, Any]) -> tuple[float, float, float, float] | None:
    bbox = provenance.get("bbox")
    if not isinstance(bbox, dict):
        return None
    values = tuple(bbox.get(key) for key in ("l", "t", "r", "b"))
    if all(isinstance(value, int | float) for value in values):
        return tuple(float(value) for value in values)
    return None


def compact_metadata(item: dict[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for key in ("self_ref", "label", "name", "caption_text", "content_layer"):
        value = item.get(key)
        if isinstance(value, str | int | float | bool):
            metadata[key] = value
    return metadata


def extract_caption(item: dict[str, Any]) -> str:
    caption = item.get("caption_text")
    if isinstance(caption, str):
        return caption
    captions = item.get("captions")
    if isinstance(captions, list):
        return " ".join(str(value) for value in captions if isinstance(value, str))
    return ""


def chunk_kind_from_label(label: str) -> ChunkKind:
    normalized = label.lower()
    if "title" in normalized or "section" in normalized or "heading" in normalized:
        return "heading"
    if "list" in normalized:
        return "list"
    if "table" in normalized:
        return "table"
    if "picture" in normalized or "image" in normalized:
        return "image"
    if normalized:
        return "text"
    return "unknown"


def chunk_kind_from_markdown_block(block: str) -> ChunkKind:
    stripped = block.strip()
    if stripped.startswith("#"):
        return "heading"
    if stripped.startswith(("-", "*", "+")):
        return "list"
    if "|" in stripped and "---" in stripped:
        return "table"
    return "text"


def markdown_blocks(markdown: str) -> tuple[str, ...]:
    return tuple(block.strip() for block in re.split(r"\n\s*\n", markdown) if block.strip())


def update_section_path(section_path: list[str], heading: str) -> list[str]:
    cleaned = clean_text(heading.lstrip("# "))
    if not cleaned:
        return section_path
    return [cleaned]


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("\xa0", " ")).strip()


def slugify(value: str, *, max_length: int = 64) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    slug = re.sub(r"-+", "-", slug)
    return slug[:max_length].strip("-")


def stable_chunk_id(source_pdf: str, index: int, text: str) -> str:
    digest = hashlib.sha256(f"{source_pdf}:{index}:{text}".encode("utf-8")).hexdigest()[:12]
    return f"chunk_{index:05d}_{digest}"


def write_parsed_document(document: ParsedPdfDocument, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{document.company_id}_{document.role}"
    json_path = output_dir / f"{stem}_parsed.json"
    markdown_path = output_dir / f"{stem}_parsed.md"

    json_path.write_text(json.dumps(document.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    markdown_path.write_text(document.markdown, encoding="utf-8")
    return json_path, markdown_path
