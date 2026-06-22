from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from app.schemas.web_context import CompanyWebContext, ScrapedImage, ScrapedPage


def build_context_pdf(context: CompanyWebContext, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=A4,
        rightMargin=48,
        leftMargin=48,
        topMargin=54,
        bottomMargin=54,
        title=f"{context.company_id} {context.role} website dump",
    )

    styles = build_styles()
    story: list[object] = []
    story.extend(title_section(context, styles))
    story.extend(crawl_inventory_section(context, styles))

    for page in context.pages:
        story.extend(page_section(page, styles))

    if context.images:
        story.extend(visual_assets_section(context.images, styles, max_width=doc.width))

    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    return output_path


def build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ContextTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=24,
            leading=30,
            alignment=TA_CENTER,
            spaceAfter=18,
        ),
        "subtitle": ParagraphStyle(
            "ContextSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#333333"),
            spaceAfter=18,
        ),
        "h1": ParagraphStyle(
            "SectionHeading",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            spaceBefore=14,
            spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "PageHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12,
            leading=16,
            spaceBefore=10,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "ContextBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            spaceAfter=6,
            splitLongWords=1,
        ),
        "small": ParagraphStyle(
            "ContextSmall",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=11,
            textColor=colors.HexColor("#444444"),
            spaceAfter=5,
            splitLongWords=1,
        ),
        "bullet": ParagraphStyle(
            "ContextBullet",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            leftIndent=14,
            firstLineIndent=-8,
            spaceAfter=4,
            splitLongWords=1,
        ),
    }


def title_section(context: CompanyWebContext, styles: dict[str, ParagraphStyle]) -> list[object]:
    metadata = [
        ["Company ID", context.company_id],
        ["Role", context.role],
        ["Root URL", context.root_url],
        ["Crawl timestamp", context.crawled_at.isoformat()],
        ["Crawled pages", str(len(context.pages))],
        ["Extracted images", str(len(context.images))],
    ]
    table = Table(metadata, colWidths=[1.45 * inch, 4.8 * inch], hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("LEADING", (0, 0), (-1, -1), 12),
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#333333")),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#dddddd")),
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f2f2f2")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return [
        Paragraph("Company Website Dump", styles["title"]),
        Paragraph("Broad same-domain scrape for the standard uploaded-PDF ingestion flow.", styles["subtitle"]),
        table,
        Spacer(1, 14),
    ]


def crawl_inventory_section(context: CompanyWebContext, styles: dict[str, ParagraphStyle]) -> list[object]:
    story: list[object] = [Paragraph("Crawled Page Inventory", styles["h1"])]
    if not context.pages:
        story.append(Paragraph("No pages were crawled.", styles["body"]))
        return story

    for index, page in enumerate(context.pages, start=1):
        title = page.title or "Untitled page"
        story.append(Paragraph(f"{index}. {escape(title)} - {escape(page.url)}", styles["bullet"]))

    story.append(Paragraph("Full Page Dump", styles["h1"]))
    return story


def page_section(page: ScrapedPage, styles: dict[str, ParagraphStyle]) -> list[object]:
    story: list[object] = [
        Paragraph(escape(page.title), styles["h1"]),
        Paragraph(f"Source URL: {escape(page.url)}", styles["small"]),
    ]

    if page.error:
        story.append(Paragraph(f"Scrape note: {escape(page.error)}", styles["small"]))

    if page.headings:
        story.append(Paragraph("Headings", styles["h2"]))
        for heading in page.headings:
            story.append(Paragraph(f"- {escape(heading)}", styles["bullet"]))

    if page.paragraphs:
        story.append(Paragraph("Extracted text", styles["h2"]))
        for paragraph in page.paragraphs:
            story.append(Paragraph(escape(paragraph), styles["body"]))

    if page.bullets:
        story.append(Paragraph("List text", styles["h2"]))
        for bullet in page.bullets:
            story.append(Paragraph(f"- {escape(bullet)}", styles["bullet"]))

    if not page.has_text and not page.error:
        story.append(Paragraph("No meaningful text was extracted from this page.", styles["body"]))

    story.append(Spacer(1, 8))
    return story


def visual_assets_section(
    images: tuple[ScrapedImage, ...],
    styles: dict[str, ParagraphStyle],
    *,
    max_width: float,
) -> list[object]:
    story: list[object] = [PageBreak(), Paragraph("Extracted Visual Assets", styles["h1"])]
    for image in images:
        if not image.path.exists():
            continue
        story.append(Paragraph(f"Source page: {escape(image.source_url)}", styles["small"]))
        story.append(Paragraph(f"Image URL: {escape(image.image_url)}", styles["small"]))
        if image.alt_text:
            story.append(Paragraph(f"Alt text: {escape(image.alt_text)}", styles["small"]))
        reportlab_image = scaled_image(image.path, max_width=max_width, max_height=2.8 * inch)
        if reportlab_image is not None:
            story.append(reportlab_image)
            story.append(Spacer(1, 12))
    return story


def scaled_image(path: Path, *, max_width: float, max_height: float) -> Image | None:
    try:
        with PILImage.open(path) as image:
            width, height = image.size
    except OSError:
        return None

    if width <= 0 or height <= 0:
        return None

    scale = min(max_width / width, max_height / height, 1.0)
    return Image(str(path), width=width * scale, height=height * scale)


def add_page_number(canvas: object, doc: SimpleDocTemplate) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawRightString(doc.pagesize[0] - doc.rightMargin, 24, f"Page {doc.page}")
    canvas.restoreState()
