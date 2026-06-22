from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from PIL import Image

from app.schemas.pdf_context import ParsedPdfImage, SourceReference
from app.services.vlm_image_parser import (
    DEFAULT_VLM_MODEL,
    FLORENCE_DETAILED_CAPTION_TASK,
    FLORENCE_OCR_TASK,
    VlmImageAnalysis,
    VlmDependencyError,
    asset_type_from_classifier_label,
    build_unified_image_description,
    clean_ocr_text,
    classify_asset_from_vlm_caption,
    is_florence2_model,
    parse_florence_task_result,
    patch_florence2_loaded_model_config,
    patch_florence2_pretrained_config_compatibility,
    rename_image_file,
    resolve_vlm_runtime,
)


class FakeCuda:
    def __init__(self, available: bool, count: int = 0) -> None:
        self._available = available
        self._count = count

    def is_available(self) -> bool:
        return self._available

    def device_count(self) -> int:
        return self._count


class FakeTorch:
    float16 = "float16"

    def __init__(self, *, cuda_available: bool, cuda_count: int = 0) -> None:
        self.cuda = FakeCuda(cuda_available, cuda_count)


class FakeConfigWithoutForcedBos:
    pass


class FakeLanguageModel:
    def __init__(self) -> None:
        self.config = FakeConfigWithoutForcedBos()


class FakeFlorenceModel:
    def __init__(self) -> None:
        self.config = FakeConfigWithoutForcedBos()
        self.config.text_config = FakeConfigWithoutForcedBos()
        self.language_model = FakeLanguageModel()


class VlmImageParserTests(unittest.TestCase):
    def test_default_vlm_model_is_florence2(self) -> None:
        self.assertEqual(DEFAULT_VLM_MODEL, "microsoft/Florence-2-large")
        self.assertTrue(is_florence2_model(DEFAULT_VLM_MODEL))
        self.assertFalse(is_florence2_model("Salesforce/blip-image-captioning-base"))

    def test_classify_asset_from_vlm_caption(self) -> None:
        self.assertEqual(classify_asset_from_vlm_caption("a blue SAP company logo"), "logo")
        self.assertEqual(classify_asset_from_vlm_caption("a chart showing revenue growth"), "chart_or_diagram")
        self.assertEqual(classify_asset_from_vlm_caption("a dashboard screenshot with analytics"), "product_screenshot")

    def test_asset_type_from_classifier_label(self) -> None:
        self.assertEqual(asset_type_from_classifier_label("a company logo or brand mark"), "logo")
        self.assertEqual(
            asset_type_from_classifier_label("a software product screenshot dashboard or user interface"),
            "product_screenshot",
        )

    def test_clean_ocr_text_collapses_lines(self) -> None:
        self.assertEqual(clean_ocr_text(" SAP  \n\n Business AI \n"), "SAP | Business AI")

    def test_parse_florence_task_result(self) -> None:
        self.assertEqual(
            parse_florence_task_result({FLORENCE_DETAILED_CAPTION_TASK: "A SAP logo."}, FLORENCE_DETAILED_CAPTION_TASK),
            "A SAP logo.",
        )
        self.assertEqual(
            parse_florence_task_result({FLORENCE_OCR_TASK: "SAP\nBusiness AI"}, FLORENCE_OCR_TASK),
            "SAP Business AI",
        )
        self.assertEqual(
            parse_florence_task_result({"<OD>": {"labels": ["truck", "logo"]}}, "<OD>"),
            "truck | logo",
        )

    def test_patch_florence2_pretrained_config_adds_forced_bos_fallback(self) -> None:
        class LocalConfig:
            pass

        self.assertFalse(hasattr(LocalConfig(), "forced_bos_token_id"))

        patch_florence2_pretrained_config_compatibility(LocalConfig)

        self.assertIsNone(LocalConfig().forced_bos_token_id)

    def test_patch_florence2_loaded_model_config_adds_forced_bos_to_nested_configs(self) -> None:
        model = FakeFlorenceModel()

        patch_florence2_loaded_model_config(model)

        self.assertIsNone(model.config.forced_bos_token_id)
        self.assertIsNone(model.config.text_config.forced_bos_token_id)
        self.assertIsNone(model.language_model.config.forced_bos_token_id)

    def test_unified_description_includes_vlm_and_ocr(self) -> None:
        image = ParsedPdfImage(
            image_id="img_1",
            company_id="sap",
            role="sender",
            source=SourceReference(source_pdf="sap.pdf", page_number=1),
            width=300,
            height=120,
            metadata={"nearby_text": "SAP Business AI"},
        )
        analysis = VlmImageAnalysis(
            caption="a blue SAP logo",
            asset_type="logo",
            model_name="test",
            classifier_model_name="test-classifier",
            classifier_label="a company logo or brand mark",
            device="cpu",
            classifier_score=0.9,
        )

        description = build_unified_image_description(image=image, analysis=analysis, ocr_text="SAP")

        self.assertIn("Visual: a blue SAP logo.", description)
        self.assertIn("Visible text: SAP.", description)
        self.assertIn("Classified as logo.", description)
        self.assertIn("Nearby document text: SAP Business AI", description)

    def test_rename_image_file_uses_caption_slug(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "raw.png"
            Image.new("RGB", (16, 16), color="white").save(path)

            renamed = rename_image_file(
                path=path,
                source_page=3,
                asset_type="logo",
                label="SAP business AI logo",
                index=4,
            )

            self.assertTrue(renamed.exists())
            self.assertFalse(path.exists())
            self.assertIn("p003_logo_sap-business-ai-logo_004", renamed.name)

    def test_resolve_vlm_runtime_auto_uses_cuda_when_available(self) -> None:
        runtime = resolve_vlm_runtime(device="auto", use_fp16=True, torch_module=FakeTorch(cuda_available=True, cuda_count=1))

        self.assertEqual(runtime.torch_device, "cuda:0")
        self.assertEqual(runtime.pipeline_device, 0)
        self.assertTrue(runtime.uses_cuda)
        self.assertEqual(runtime.torch_dtype, "float16")

    def test_resolve_vlm_runtime_auto_uses_cpu_without_cuda(self) -> None:
        runtime = resolve_vlm_runtime(device="auto", use_fp16=True, torch_module=FakeTorch(cuda_available=False))

        self.assertEqual(runtime.torch_device, "cpu")
        self.assertEqual(runtime.pipeline_device, -1)
        self.assertFalse(runtime.uses_cuda)
        self.assertIsNone(runtime.torch_dtype)

    def test_resolve_vlm_runtime_explicit_cuda_fails_without_cuda(self) -> None:
        with self.assertRaises(VlmDependencyError):
            resolve_vlm_runtime(device="cuda", use_fp16=True, torch_module=FakeTorch(cuda_available=False))


if __name__ == "__main__":
    unittest.main()
