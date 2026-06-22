from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path
from urllib.parse import urljoin, urlparse, urlunparse

import httpx
from bs4 import BeautifulSoup
from bs4.element import Tag
from PIL import Image, UnidentifiedImageError

from app.schemas.web_context import CompanyRole, CompanyWebContext, ScrapedImage, ScrapedPage

USER_AGENT = "auto-genai-marketing-web-to-pdf/1.0 (public-company-context-pdf-generator)"

RELEVANT_PATH_TERMS = (
    "about",
    "product",
    "products",
    "solution",
    "solutions",
    "industry",
    "industries",
    "customer",
    "customers",
    "case-study",
    "case-studies",
    "cases",
    "service",
    "services",
    "platform",
    "technology",
)

IGNORED_PATH_TERMS = (
    "login",
    "signin",
    "sign-in",
    "signup",
    "sign-up",
    "register",
    "privacy",
    "terms",
    "cookie",
    "cookies",
    "legal",
    "newsletter",
    "unsubscribe",
)

IMAGE_RELEVANCE_TERMS = (
    "logo",
    "brand",
    "hero",
    "banner",
    "product",
    "solution",
    "platform",
    "customer",
)

NON_HTML_PATH_EXTENSIONS = (
    ".7z",
    ".avi",
    ".css",
    ".csv",
    ".doc",
    ".docx",
    ".eot",
    ".gif",
    ".gz",
    ".ico",
    ".jpeg",
    ".jpg",
    ".js",
    ".json",
    ".mp3",
    ".mp4",
    ".pdf",
    ".png",
    ".ppt",
    ".pptx",
    ".rar",
    ".svg",
    ".tar",
    ".ttf",
    ".webm",
    ".webp",
    ".woff",
    ".woff2",
    ".xls",
    ".xlsx",
    ".xml",
    ".zip",
)

BOILERPLATE_TEXT_MARKERS = (
    "accept all cookies",
    "manage cookies",
    "cookie preferences",
    "privacy preferences",
    "all rights reserved",
    "newsletter",
    "subscribe to",
    "sign up for",
    "skip to content",
)

REMOVABLE_ATTRIBUTE_MARKERS = (
    "cookie",
    "consent",
    "newsletter",
    "subscribe",
    "modal",
    "popup",
)

TEXT_BLOCK_LIMIT = 500
DEFAULT_IMAGE_DOWNLOAD_LIMIT = 100
MAX_IMAGE_BYTES = 5 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ImageCandidate:
    image_url: str
    source_url: str
    alt_text: str
    score: int


def crawl_company_website(
    *,
    root_url: str,
    company_id: str,
    role: CompanyRole,
    assets_dir: Path,
    max_pages: int = 100,
    max_images: int = DEFAULT_IMAGE_DOWNLOAD_LIMIT,
    timeout: float = 10.0,
    politeness_delay_seconds: float = 0.2,
) -> CompanyWebContext:
    if max_pages < 1:
        raise ValueError("max_pages must be at least 1")
    if max_images < 0:
        raise ValueError("max_images must be 0 or greater")
    if timeout <= 0:
        raise ValueError("timeout must be greater than 0")

    normalized_root_url = canonicalize_url(ensure_http_url(root_url))
    seen_urls: set[str] = set()
    queued: set[str] = {normalized_root_url}
    queue: list[str] = [normalized_root_url]
    pages: list[ScrapedPage] = []
    image_candidates: dict[str, ImageCandidate] = {}

    headers = {"User-Agent": USER_AGENT}
    with httpx.Client(headers=headers, follow_redirects=True, timeout=timeout) as client:
        while queue and len(pages) < max_pages:
            page_url = queue.pop(0)
            queued.discard(page_url)
            if page_url in seen_urls:
                continue
            seen_urls.add(page_url)

            try:
                response = client.get(page_url)
                response.raise_for_status()
            except httpx.HTTPError as exc:
                pages.append(
                    ScrapedPage(
                        url=page_url,
                        title="Request failed",
                        error=f"{type(exc).__name__}: {exc}",
                    )
                )
                continue

            effective_url = canonicalize_url(str(response.url))
            if effective_url in seen_urls and effective_url != page_url:
                continue
            seen_urls.add(effective_url)

            if not is_same_domain_url(effective_url, normalized_root_url):
                pages.append(
                    ScrapedPage(
                        url=page_url,
                        title="Skipped external redirect",
                        error=f"Redirected outside root domain: {effective_url}",
                    )
                )
                continue

            content_type = response.headers.get("content-type", "")
            if "html" not in content_type.lower():
                pages.append(
                    ScrapedPage(
                        url=effective_url,
                        title="Skipped non-HTML response",
                        error=f"Unsupported content type: {content_type or 'unknown'}",
                    )
                )
                continue

            html = response.text
            pages.append(extract_text_from_html(html, effective_url))

            soup = BeautifulSoup(html, "html.parser")
            for candidate in extract_image_candidates(soup, effective_url, company_id):
                existing = image_candidates.get(candidate.image_url)
                if existing is None or candidate.score > existing.score:
                    image_candidates[candidate.image_url] = candidate

            discovered_links = [
                link
                for link in extract_crawlable_links(soup, effective_url, normalized_root_url)
                if link not in seen_urls and link not in queued
            ]
            discovered_links.sort(key=rank_url_for_crawl)

            for link in discovered_links:
                if len(queue) >= max_pages * 5:
                    break
                queued.add(link)
                queue.append(link)

            if queue and len(pages) < max_pages:
                time.sleep(politeness_delay_seconds)

        images = download_candidate_images(
            client=client,
            candidates=tuple(sorted(image_candidates.values(), key=lambda item: (-item.score, item.image_url))),
            assets_dir=assets_dir,
            company_id=company_id,
            max_images=max_images,
        )

    return CompanyWebContext(
        company_id=company_id,
        role=role,
        root_url=normalized_root_url,
        crawled_at=datetime.now(UTC),
        pages=tuple(pages),
        images=tuple(images),
    )


def ensure_http_url(url: str) -> str:
    stripped = url.strip()
    if not stripped:
        raise ValueError("url must not be empty")
    parsed = urlparse(stripped)
    if not parsed.scheme:
        return f"https://{stripped}"
    if parsed.scheme not in {"http", "https"}:
        raise ValueError("url must use http or https")
    return stripped


def canonicalize_url(url: str) -> str:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path or "/"
    if path != "/":
        path = path.rstrip("/")
    return urlunparse((scheme, netloc, path, "", "", ""))


def canonicalize_resource_url(url: str) -> str:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path or "/"
    return urlunparse((scheme, netloc, path, parsed.params, parsed.query, ""))


def resolve_crawlable_url(href: str | None, current_url: str, root_url: str) -> str | None:
    if not href:
        return None
    stripped = href.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.lower().startswith(("mailto:", "tel:", "javascript:", "data:")):
        return None

    absolute_url = canonicalize_url(urljoin(current_url, stripped))
    parsed = urlparse(absolute_url)
    if parsed.scheme not in {"http", "https"}:
        return None
    if not is_same_domain_url(absolute_url, root_url):
        return None

    normalized_path = parsed.path.lower()
    if normalized_path.endswith(NON_HTML_PATH_EXTENSIONS):
        return None
    if any(term in normalized_path for term in IGNORED_PATH_TERMS):
        return None
    return absolute_url


def is_same_domain_url(candidate_url: str, root_url: str) -> bool:
    return _normalized_host(candidate_url) == _normalized_host(root_url)


def rank_url_for_crawl(url: str) -> tuple[int, int, str]:
    parsed = urlparse(url)
    path = parsed.path.lower().strip("/")
    score = 0
    if not path:
        score -= 100
    relevance_scores = tuple(50 - index for index, term in enumerate(RELEVANT_PATH_TERMS) if term in path)
    if relevance_scores:
        score -= max(relevance_scores)
    score += path.count("/") * 8
    return (score, len(path), url)


def extract_crawlable_links(soup: BeautifulSoup, current_url: str, root_url: str) -> tuple[str, ...]:
    links: list[str] = []
    for anchor in soup.find_all("a", href=True):
        if not isinstance(anchor, Tag):
            continue
        resolved = resolve_crawlable_url(anchor.get("href"), current_url, root_url)
        if resolved is not None:
            links.append(resolved)
    return tuple(dict.fromkeys(links))


def extract_text_from_html(html: str, url: str, seen_text: set[str] | None = None) -> ScrapedPage:
    soup = BeautifulSoup(html, "html.parser")
    remove_unhelpful_nodes(soup)

    title = ""
    if soup.title:
        title = clean_text(soup.title.get_text(" "))

    headings = unique_texts(
        clean_text(tag.get_text(" "))
        for tag in soup.find_all(re.compile(r"^h[1-4]$"))
        if isinstance(tag, Tag)
    )

    paragraph_blocks = unique_texts(
        clean_text(tag.get_text(" "))
        for tag in soup.find_all("p")
        if isinstance(tag, Tag)
    )
    body_blocks = extract_body_text_lines(soup)
    paragraphs = filter_meaningful_texts(
        unique_texts((*paragraph_blocks, *body_blocks)),
        min_chars=20,
        seen_text=seen_text,
        limit=TEXT_BLOCK_LIMIT,
    )

    bullets = unique_texts(
        clean_text(tag.get_text(" "))
        for tag in soup.find_all("li")
        if isinstance(tag, Tag)
    )
    bullets = filter_meaningful_texts(bullets, min_chars=2, seen_text=seen_text, limit=TEXT_BLOCK_LIMIT)

    if not paragraphs:
        paragraphs = extract_fallback_paragraphs(soup, seen_text=seen_text)

    filtered_headings = filter_meaningful_texts(headings, min_chars=2, seen_text=None, limit=TEXT_BLOCK_LIMIT)
    page_title = title or (filtered_headings[0] if filtered_headings else url)

    return ScrapedPage(
        url=url,
        title=page_title,
        headings=tuple(filtered_headings),
        paragraphs=tuple(paragraphs),
        bullets=tuple(bullets),
    )


def clean_text(value: str) -> str:
    normalized = value.replace("\xa0", " ").replace("\u200b", "")
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def remove_unhelpful_nodes(soup: BeautifulSoup) -> None:
    for tag_name in ("script", "style", "noscript", "svg", "canvas", "iframe", "nav"):
        for tag in soup.find_all(tag_name):
            if isinstance(tag, Tag) and not is_decomposed_tag(tag):
                tag.decompose()

    for tag in soup.find_all(attrs={"role": re.compile(r"^(navigation|contentinfo)$", re.I)}):
        if isinstance(tag, Tag) and not is_decomposed_tag(tag):
            tag.decompose()

    for tag in soup.find_all(True):
        if not isinstance(tag, Tag) or is_decomposed_tag(tag):
            continue
        attributes = removable_attribute_text(tag)
        if any(marker in attributes for marker in REMOVABLE_ATTRIBUTE_MARKERS):
            tag.decompose()


def is_decomposed_tag(tag: Tag) -> bool:
    return tag.attrs is None


def removable_attribute_text(tag: Tag) -> str:
    class_value = tag.get("class", "")
    if isinstance(class_value, str):
        class_text = class_value
    elif isinstance(class_value, Iterable):
        class_text = " ".join(str(value) for value in class_value)
    else:
        class_text = ""

    values = (
        tag.get("id", ""),
        class_text,
        tag.get("aria-label", ""),
    )
    return " ".join(value for value in values if isinstance(value, str)).lower()


def unique_texts(values: Iterable[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if not isinstance(value, str):
            continue
        cleaned = clean_text(value)
        if not cleaned:
            continue
        fingerprint = text_fingerprint(cleaned)
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        result.append(cleaned)
    return tuple(result)


def filter_meaningful_texts(
    values: tuple[str, ...],
    *,
    min_chars: int,
    seen_text: set[str] | None,
    limit: int,
) -> tuple[str, ...]:
    filtered: list[str] = []
    for value in values:
        if len(value) < min_chars or looks_like_boilerplate(value):
            continue
        fingerprint = text_fingerprint(value)
        if seen_text is not None:
            if fingerprint in seen_text:
                continue
            seen_text.add(fingerprint)
        filtered.append(value)
        if len(filtered) >= limit:
            break
    return tuple(filtered)


def extract_fallback_paragraphs(soup: BeautifulSoup, seen_text: set[str] | None) -> tuple[str, ...]:
    candidates = extract_body_text_lines(soup)
    return filter_meaningful_texts(candidates, min_chars=65, seen_text=seen_text, limit=TEXT_BLOCK_LIMIT)


def extract_body_text_lines(soup: BeautifulSoup) -> tuple[str, ...]:
    body = soup.body or soup
    lines = [clean_text(line) for line in body.get_text("\n").splitlines()]
    return tuple(line for line in lines if line)


def looks_like_boilerplate(value: str) -> bool:
    lowered = value.lower()
    if any(marker in lowered for marker in BOILERPLATE_TEXT_MARKERS):
        return True
    if len(value) < 80 and lowered in {"privacy policy", "terms of service", "cookie policy"}:
        return True
    return False


def text_fingerprint(value: str) -> str:
    lowered = value.lower()
    return re.sub(r"[^a-z0-9]+", " ", lowered).strip()


def extract_image_candidates(soup: BeautifulSoup, page_url: str, company_id: str) -> tuple[ImageCandidate, ...]:
    candidates: dict[str, ImageCandidate] = {}

    for selector in (
        {"property": "og:image"},
        {"property": "og:image:secure_url"},
        {"name": "twitter:image"},
    ):
        meta = soup.find("meta", attrs=selector)
        if not isinstance(meta, Tag):
            continue
        content = meta.get("content")
        if isinstance(content, str):
            add_image_candidate(candidates, content, page_url, "", company_id, base_score=30)

    for img in soup.find_all("img"):
        if not isinstance(img, Tag):
            continue
        source = first_image_source(img)
        alt_text = clean_text(str(img.get("alt", "")))
        add_image_candidate(candidates, source, page_url, alt_text, company_id, base_score=0)

    return tuple(candidates.values())


def first_image_source(img: Tag) -> str | None:
    for attribute in ("src", "data-src", "data-lazy-src", "data-original"):
        value = img.get(attribute)
        if isinstance(value, str) and value.strip():
            return value
    srcset = img.get("srcset")
    if isinstance(srcset, str) and srcset.strip():
        parts = [part.strip().split(" ")[0] for part in srcset.split(",") if part.strip()]
        if parts:
            return parts[-1]
    return None


def add_image_candidate(
    candidates: dict[str, ImageCandidate],
    raw_url: str | None,
    page_url: str,
    alt_text: str,
    company_id: str,
    *,
    base_score: int,
) -> None:
    if not raw_url:
        return
    image_url = canonicalize_resource_url(urljoin(page_url, raw_url.strip()))
    if not is_supported_image_url(image_url):
        return
    score = base_score + score_image_candidate(image_url, alt_text, company_id)
    candidate = ImageCandidate(
        image_url=image_url,
        source_url=page_url,
        alt_text=alt_text,
        score=score,
    )
    existing = candidates.get(image_url)
    if existing is None or candidate.score > existing.score:
        candidates[image_url] = candidate


def is_supported_image_url(image_url: str) -> bool:
    parsed = urlparse(image_url)
    if parsed.scheme not in {"http", "https"}:
        return False
    lowered_path = parsed.path.lower()
    if lowered_path.endswith((".svg", ".ico", ".gif")):
        return False
    return True


def score_image_candidate(image_url: str, alt_text: str, company_id: str) -> int:
    lowered = f"{urlparse(image_url).path} {alt_text}".lower()
    score = 0
    for index, term in enumerate(IMAGE_RELEVANCE_TERMS):
        if term in lowered:
            score += 50 - index
    compact_company_id = re.sub(r"[^a-z0-9]+", "", company_id.lower())
    compact_text = re.sub(r"[^a-z0-9]+", "", lowered)
    if compact_company_id and compact_company_id in compact_text:
        score += 25
    return score


def download_candidate_images(
    *,
    client: httpx.Client,
    candidates: tuple[ImageCandidate, ...],
    assets_dir: Path,
    company_id: str,
    max_images: int,
) -> list[ScrapedImage]:
    downloaded: list[ScrapedImage] = []
    for candidate in candidates:
        if len(downloaded) >= max_images:
            break
        scraped_image = download_image(client, candidate, assets_dir, company_id, index=len(downloaded) + 1)
        if scraped_image is not None:
            downloaded.append(scraped_image)
    return downloaded


def download_image(
    client: httpx.Client,
    candidate: ImageCandidate,
    assets_dir: Path,
    company_id: str,
    *,
    index: int,
) -> ScrapedImage | None:
    try:
        response = client.get(candidate.image_url)
        response.raise_for_status()
    except httpx.HTTPError:
        return None

    content_type = response.headers.get("content-type", "")
    if "image" not in content_type.lower() or len(response.content) > MAX_IMAGE_BYTES:
        return None

    try:
        with Image.open(BytesIO(response.content)) as image:
            width, height = image.size
            if width < 80 or height < 80:
                return None
            image.thumbnail((1200, 800))
            output_image = image.convert("RGBA") if image.mode in {"RGBA", "LA", "P"} else image.convert("RGB")
            assets_dir.mkdir(parents=True, exist_ok=True)
            output_path = assets_dir / image_filename(index, company_id, candidate.image_url)
            output_image.save(output_path, format="PNG")
    except (OSError, UnidentifiedImageError):
        return None

    return ScrapedImage(
        source_url=candidate.source_url,
        image_url=candidate.image_url,
        path=output_path,
        alt_text=candidate.alt_text,
        content_type=content_type,
    )


def image_filename(index: int, company_id: str, image_url: str) -> str:
    safe_company_id = re.sub(r"[^a-zA-Z0-9_-]+", "-", company_id).strip("-") or "company"
    digest = hashlib.sha256(image_url.encode("utf-8")).hexdigest()[:10]
    return f"{index:02d}_{safe_company_id}_{digest}.png"


def _normalized_host(url: str) -> str:
    host = urlparse(url).hostname or ""
    lowered = host.lower()
    return lowered[4:] if lowered.startswith("www.") else lowered
