from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from PIL import Image

from app.schemas.pdf_context import ParsedPdfImage
from app.services.progress import ProgressReporter, progress_iter

DEFAULT_VLM_MODEL = "microsoft/Florence-2-large"
DEFAULT_VLM_CLASSIFIER_MODEL = "openai/clip-vit-base-patch32"
FLORENCE_DETAILED_CAPTION_TASK = "<DETAILED_CAPTION>"
FLORENCE_CAPTION_TASK = "<CAPTION>"
FLORENCE_OCR_TASK = "<OCR>"
FLORENCE2_CONFIG_COMPAT_DEFAULTS = {
    "forced_bos_token_id": None,
}

ASSET_CLASSIFICATION_LABELS = {
    "logo": "a company logo or brand mark",
    "chart_or_diagram": "a chart diagram infographic or presentation visual",
    "product_screenshot": "a software product screenshot dashboard or user interface",
    "people_photo": "a photo of people employees customers or a team",
    "icon": "a small icon symbol or pictogram",
    "table_image": "a table spreadsheet or grid of data",
    "decorative_visual": "a decorative abstract background visual",
}


class VlmDependencyError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class VlmImageAnalysis:
    caption: str
    asset_type: str
    model_name: str
    classifier_model_name: str
    classifier_label: str
    device: str
    classifier_score: float | None = None
    ocr_text: str = ""
    ocr_source: str = ""


@dataclass(frozen=True, slots=True)
class VlmRuntime:
    torch_device: str
    pipeline_device: int
    uses_cuda: bool
    torch_dtype: Any | None


class HuggingFaceVlmImageAnalyzer:
    def __init__(
        self,
        *,
        model_name: str = DEFAULT_VLM_MODEL,
        classifier_model_name: str | None = DEFAULT_VLM_CLASSIFIER_MODEL,
        device: str | int = "auto",
        use_fp16: bool = True,
    ) -> None:
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise VlmDependencyError(
                "Torch and Transformers are not installed. Run .\\launch-local.ps1 so it installs the pinned "
                "CUDA PyTorch wheels plus project requirements."
            ) from exc

        self.model_name = model_name
        self.classifier_model_name = classifier_model_name or ""
        self.backend = "florence2" if is_florence2_model(model_name) else "blip"
        runtime = resolve_vlm_runtime(device=device, use_fp16=use_fp16, torch_module=torch)
        self.device = runtime.torch_device
        self.pipeline_device = runtime.pipeline_device
        self.torch_dtype = runtime.torch_dtype
        model_kwargs = {"torch_dtype": runtime.torch_dtype} if runtime.torch_dtype is not None else {}

        if self.backend == "florence2":
            # Florence-2 remote code in some Transformers versions does not expose
            # the SDPA support flag expected by the default attention resolver.
            # Eager attention is slower, but avoids model-load failures.
            model_kwargs["attn_implementation"] = "eager"
            try:
                from transformers import AutoModelForCausalLM, AutoProcessor, PretrainedConfig
            except ImportError as exc:
                raise VlmDependencyError(
                    "Florence-2 requires AutoProcessor and AutoModelForCausalLM from Transformers. "
                    "Run .\\launch-local.ps1 so it installs the pinned VLM dependencies."
                ) from exc
            patch_florence2_pretrained_config_compatibility(PretrainedConfig)
            self.processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                trust_remote_code=True,
                **model_kwargs,
            ).to(self.device)
            patch_florence2_loaded_model_config(self.model)
        else:
            try:
                from transformers import BlipForConditionalGeneration, BlipProcessor
            except ImportError as exc:
                raise VlmDependencyError(
                    "BLIP image captioning requires BlipProcessor and BlipForConditionalGeneration from transformers. "
                    "Install project dependencies with: python -m pip install -r requirements.txt"
                ) from exc
            self.processor = BlipProcessor.from_pretrained(model_name)
            self.model = BlipForConditionalGeneration.from_pretrained(model_name, **model_kwargs).to(self.device)

        self.model.eval()
        self.classifier = (
            pipeline("zero-shot-image-classification", model=classifier_model_name, device=self.pipeline_device)
            if classifier_model_name
            else None
        )

    def analyze(self, image_path: Path) -> VlmImageAnalysis:
        caption = self.caption_image(image_path)
        ocr_text = self.ocr_image(image_path)
        asset_type, classifier_label, classifier_score = self.classify_image(image_path)
        return VlmImageAnalysis(
            caption=caption,
            asset_type=asset_type or classify_asset_from_vlm_caption(f"{caption} {ocr_text}"),
            model_name=self.model_name,
            classifier_model_name=self.classifier_model_name,
            classifier_label=classifier_label,
            device=self.device,
            classifier_score=classifier_score,
            ocr_text=ocr_text,
            ocr_source="florence-2" if ocr_text and self.backend == "florence2" else "",
        )

    def caption_image(self, image_path: Path) -> str:
        if self.backend == "florence2":
            return self.run_florence_task(image_path, FLORENCE_DETAILED_CAPTION_TASK) or self.run_florence_task(
                image_path,
                FLORENCE_CAPTION_TASK,
            )
        with Image.open(image_path) as image:
            rgb_image = image.convert("RGB")
            inputs = self.processor(rgb_image, return_tensors="pt").to(self.device)
            output_ids = self.model.generate(**inputs, max_new_tokens=40)
            return clean_text(self.processor.decode(output_ids[0], skip_special_tokens=True))

    def ocr_image(self, image_path: Path) -> str:
        if self.backend != "florence2":
            return ""
        return clean_ocr_text(self.run_florence_task(image_path, FLORENCE_OCR_TASK, max_new_tokens=1024))

    def run_florence_task(self, image_path: Path, task_prompt: str, *, max_new_tokens: int = 1024) -> str:
        with Image.open(image_path) as image:
            rgb_image = image.convert("RGB")
            inputs = self.processor(text=task_prompt, images=rgb_image, return_tensors="pt")
            if self.torch_dtype is not None:
                inputs = inputs.to(self.device, self.torch_dtype)
            else:
                inputs = inputs.to(self.device)
            generated_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                pixel_values=inputs["pixel_values"],
                max_new_tokens=max_new_tokens,
                num_beams=1,
                do_sample=False,
                use_cache=False,
            )
            generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=False)[0]
            parsed = self.processor.post_process_generation(
                generated_text,
                task=task_prompt,
                image_size=(rgb_image.width, rgb_image.height),
            )
            return parse_florence_task_result(parsed, task_prompt)

    def classify_image(self, image_path: Path) -> tuple[str, str, float | None]:
        if self.classifier is None:
            return "", "", None
        labels = list(ASSET_CLASSIFICATION_LABELS.values())
        result = self.classifier(str(image_path), candidate_labels=labels)
        if not isinstance(result, list) or not result:
            return "", "", None
        top = result[0]
        if not isinstance(top, dict):
            return "", "", None
        label = str(top.get("label", ""))
        score = top.get("score")
        asset_type = asset_type_from_classifier_label(label)
        return asset_type, label, float(score) if isinstance(score, int | float) else None


def enrich_images_with_vlm(
    images: tuple[ParsedPdfImage, ...],
    *,
    model_name: str = DEFAULT_VLM_MODEL,
    classifier_model_name: str | None = DEFAULT_VLM_CLASSIFIER_MODEL,
    max_images: int | None = None,
    device: str | int = "auto",
    use_fp16: bool = True,
    progress: ProgressReporter | None = None,
) -> tuple[ParsedPdfImage, ...]:
    analyzer = HuggingFaceVlmImageAnalyzer(
        model_name=model_name,
        classifier_model_name=classifier_model_name,
        device=device,
        use_fp16=use_fp16,
    )
    enriched: list[ParsedPdfImage] = []
    processed = 0

    image_items = enumerate(images, start=1)
    for index, image in progress_iter(progress, image_items, desc="VLM image enrichment", total=len(images), unit="image"):
        if image.path is None or not image.path.exists() or (max_images is not None and processed >= max_images):
            enriched.append(image)
            continue

        analysis = analyzer.analyze(image.path)
        ocr_text = analysis.ocr_text
        ocr_source = analysis.ocr_source
        if not ocr_text:
            ocr_text, ocr_source = extract_image_ocr_text(image.path)
        new_path = rename_image_file(
            path=image.path,
            source_page=image.source.page_number,
            asset_type=analysis.asset_type,
            label=analysis.caption,
            index=index,
        )
        metadata = dict(image.metadata or {})
        metadata["vlm_model"] = analysis.model_name
        metadata["vlm_classifier_model"] = analysis.classifier_model_name
        metadata["vlm_classifier_label"] = analysis.classifier_label
        metadata["vlm_device"] = analysis.device
        if analysis.classifier_score is not None:
            metadata["vlm_classifier_score"] = analysis.classifier_score
        metadata["original_path"] = str(image.path)
        if ocr_text:
            metadata["ocr_text"] = ocr_text
            metadata["ocr_source"] = ocr_source

        enriched.append(
            replace(
                image,
                path=new_path,
                asset_type=analysis.asset_type,
                vlm_caption=analysis.caption,
                classification_source="vlm",
                description=build_unified_image_description(
                    image=image,
                    analysis=analysis,
                    ocr_text=ocr_text,
                ),
                metadata=metadata,
            )
        )
        processed += 1

    return tuple(enriched)


def extract_image_ocr_text(image_path: Path) -> tuple[str, str]:
    try:
        import pytesseract
    except ImportError:
        return "", ""

    try:
        with Image.open(image_path) as image:
            text = pytesseract.image_to_string(preprocess_ocr_image(image))
    except Exception:
        return "", ""
    cleaned = clean_ocr_text(text)
    return (cleaned, "pytesseract") if cleaned else ("", "")


def preprocess_ocr_image(image: Image.Image) -> Image.Image:
    grayscale = image.convert("L")
    width, height = grayscale.size
    if width < 1200 and height < 1200:
        scale = max(2, min(4, int(1200 / max(width, height, 1))))
        grayscale = grayscale.resize((width * scale, height * scale))
    return grayscale


def clean_ocr_text(value: str, *, max_length: int = 500) -> str:
    lines = []
    for line in str(value or "").splitlines():
        cleaned = clean_text(line)
        if len(cleaned) >= 2:
            lines.append(cleaned)
    text = " | ".join(lines)
    text = re.sub(r"\s+", " ", text).strip(" |")
    if len(text) <= max_length:
        return text
    return text[:max_length].rsplit(" ", 1)[0].rstrip(".,;:|") + "..."


def is_florence2_model(model_name: str) -> bool:
    return "florence-2" in str(model_name or "").lower()


def patch_florence2_pretrained_config_compatibility(pretrained_config_class: Any) -> None:
    for attr, default_value in FLORENCE2_CONFIG_COMPAT_DEFAULTS.items():
        if not hasattr(pretrained_config_class, attr):
            setattr(pretrained_config_class, attr, default_value)


def patch_florence2_loaded_model_config(model: Any) -> None:
    configs = [getattr(model, "config", None)]
    text_config = getattr(configs[0], "text_config", None) if configs[0] is not None else None
    configs.append(text_config)
    language_model = getattr(model, "language_model", None)
    configs.append(getattr(language_model, "config", None))
    for config in configs:
        if config is None:
            continue
        for attr, default_value in FLORENCE2_CONFIG_COMPAT_DEFAULTS.items():
            if not hasattr(config, attr):
                setattr(config, attr, default_value)


def parse_florence_task_result(parsed: Any, task_prompt: str) -> str:
    if isinstance(parsed, dict):
        value = parsed.get(task_prompt)
        if value is None and len(parsed) == 1:
            value = next(iter(parsed.values()))
        return clean_florence_value(value)
    return clean_florence_value(parsed)


def clean_florence_value(value: Any) -> str:
    if isinstance(value, str):
        return clean_text(value)
    if isinstance(value, list | tuple):
        return clean_text(" | ".join(str(item) for item in value if str(item).strip()))
    if isinstance(value, dict):
        labels = value.get("labels")
        if isinstance(labels, list | tuple):
            return clean_text(" | ".join(str(item) for item in labels if str(item).strip()))
        return clean_text(jsonish_flatten(value))
    return clean_text(str(value or ""))


def jsonish_flatten(value: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in value.values():
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, list | tuple):
            parts.extend(str(child) for child in item if isinstance(child, str | int | float))
    return " | ".join(parts)


def resolve_vlm_runtime(*, device: str | int, use_fp16: bool, torch_module: Any) -> VlmRuntime:
    if isinstance(device, int):
        requested = "cpu" if device < 0 else f"cuda:{device}"
    else:
        requested = device.strip().lower()

    cuda_available = bool(torch_module.cuda.is_available())
    if requested in {"", "auto"}:
        if cuda_available:
            cuda_index = 0
            return VlmRuntime(
                torch_device="cuda:0",
                pipeline_device=0,
                uses_cuda=True,
                torch_dtype=torch_module.float16 if use_fp16 else None,
            )
        return VlmRuntime(torch_device="cpu", pipeline_device=-1, uses_cuda=False, torch_dtype=None)

    if requested == "cpu" or requested == "-1":
        return VlmRuntime(torch_device="cpu", pipeline_device=-1, uses_cuda=False, torch_dtype=None)

    if requested == "cuda":
        requested = "cuda:0"
    if requested.startswith("cuda"):
        if not cuda_available:
            raise VlmDependencyError("CUDA was requested for VLM processing, but torch.cuda.is_available() is false.")
        raw_index = requested.split(":", 1)[1] if ":" in requested else "0"
        try:
            cuda_index = int(raw_index)
        except ValueError as exc:
            raise VlmDependencyError(f"Invalid CUDA device index: {raw_index!r}.") from exc
        if cuda_index < 0:
            raise VlmDependencyError(f"Invalid CUDA device index: {cuda_index}.")
        if cuda_index >= torch_module.cuda.device_count():
            raise VlmDependencyError(
                f"CUDA device {cuda_index} was requested, but only {torch_module.cuda.device_count()} device(s) are visible."
            )
        return VlmRuntime(
            torch_device=f"cuda:{cuda_index}",
            pipeline_device=cuda_index,
            uses_cuda=True,
            torch_dtype=torch_module.float16 if use_fp16 else None,
        )

    if requested.isdigit():
        return resolve_vlm_runtime(device=f"cuda:{requested}", use_fp16=use_fp16, torch_module=torch_module)

    raise VlmDependencyError(f"Unsupported VLM device value: {device!r}. Use auto, cpu, cuda, cuda:0, or a device index.")


def classify_asset_from_vlm_caption(caption: str) -> str:
    normalized = caption.lower()
    if any(term in normalized for term in ("logo", "brand mark", "trademark")):
        return "logo"
    if any(term in normalized for term in ("chart", "graph", "diagram", "infographic", "flowchart")):
        return "chart_or_diagram"
    if any(term in normalized for term in ("screenshot", "dashboard", "interface", "screen")):
        return "product_screenshot"
    if any(term in normalized for term in ("person", "people", "team", "man", "woman", "group")):
        return "people_photo"
    if "icon" in normalized:
        return "icon"
    if any(term in normalized for term in ("table", "spreadsheet")):
        return "table_image"
    return "visual_asset"


def asset_type_from_classifier_label(label: str) -> str:
    normalized = label.lower()
    for asset_type, configured_label in ASSET_CLASSIFICATION_LABELS.items():
        if normalized == configured_label.lower():
            return asset_type
    return ""


def build_unified_image_description(*, image: ParsedPdfImage, analysis: VlmImageAnalysis, ocr_text: str = "") -> str:
    parts: list[str] = []
    if analysis.caption:
        parts.append(f"Visual: {analysis.caption}.")
    if ocr_text:
        parts.append(f"Visible text: {ocr_text}.")
    if analysis.asset_type:
        parts.append(f"Classified as {analysis.asset_type.replace('_', ' ')}.")
    if analysis.classifier_label:
        score_text = f" ({analysis.classifier_score:.3f})" if analysis.classifier_score is not None else ""
        parts.append(f"Classifier: {analysis.classifier_label}{score_text}.")
    if image.source.page_number is not None:
        parts.append(f"Source page {image.source.page_number}.")
    if image.width is not None and image.height is not None:
        parts.append(f"Image size {image.width}x{image.height} px.")
    if image.caption:
        parts.append(f"PDF caption: {image.caption}")
    nearby_text = (image.metadata or {}).get("nearby_text")
    if isinstance(nearby_text, str) and nearby_text:
        parts.append(f"Nearby document text: {nearby_text}")
    return " ".join(parts)


def build_vlm_description(*, image: ParsedPdfImage, analysis: VlmImageAnalysis) -> str:
    return build_unified_image_description(image=image, analysis=analysis)


def rename_image_file(*, path: Path, source_page: int | None, asset_type: str, label: str, index: int) -> Path:
    page_prefix = f"p{source_page:03d}" if source_page is not None else "p000"
    slug = slugify(label) or asset_type
    new_name = f"{page_prefix}_{asset_type}_{slug}_{index:03d}{path.suffix.lower() or '.png'}"
    new_path = path.with_name(new_name)
    if new_path == path:
        return path
    counter = 2
    while new_path.exists():
        new_path = path.with_name(f"{page_prefix}_{asset_type}_{slug}_{index:03d}_{counter}{path.suffix.lower() or '.png'}")
        counter += 1
    path.rename(new_path)
    return new_path


def slugify(value: str, *, max_length: int = 64) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value.lower()).strip("-")
    slug = re.sub(r"-+", "-", slug)
    return slug[:max_length].strip("-")


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("\xa0", " ")).strip()
