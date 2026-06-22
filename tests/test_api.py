from __future__ import annotations

import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api import main as api_main
from app.services.b2b_pipeline_runner import PipelineRunConfig, PipelineRunResult, pipeline_run_dir


class ApiTests(unittest.TestCase):
    def test_generate_article_uploads_files_and_returns_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            captured: dict[str, PipelineRunConfig] = {}

            def fake_run(config: PipelineRunConfig, **_kwargs: object) -> PipelineRunResult:
                captured["config"] = config
                run_dir = pipeline_run_dir(config.normalized())
                write_fake_run(run_dir=run_dir, config=config)
                now = datetime.now(UTC)
                return PipelineRunResult(
                    status="completed",
                    run_dir=run_dir,
                    manifest_path=run_dir / "manifest.json",
                    started_at=now,
                    completed_at=now,
                    stages=(),
                    outputs={},
                    warnings=(),
                    duration_seconds=0.1,
                )

            with patch.object(api_main, "RUNS_ROOT", tmp_dir / "runs"), patch.object(
                api_main, "UPLOADS_ROOT", tmp_dir / "uploads"
            ), patch.object(api_main, "run_b2b_pipeline", fake_run):
                client = TestClient(api_main.app)
                response = client.post(
                    "/api/generate-article",
                    data={
                        "sender_id": "SAP",
                        "receiver_id": "DHL",
                        "article_mode": "prompt",
                        "prompt": "Write about logistics automation.",
                        "article_provider": "mock",
                        "opportunity_provider": "mock",
                        "body_max_words": "120",
                        "selling_point_count": "2",
                        "extract_images": "true",
                        "use_cache": "true",
                        "write_prompts": "true",
                    },
                    files={
                        "sender_pdf": ("sender.pdf", b"%PDF-1.4 sender", "application/pdf"),
                        "receiver_pdf": ("receiver.pdf", b"%PDF-1.4 receiver", "application/pdf"),
                    },
                )

            self.assertEqual(response.status_code, 200, response.text)
            payload = response.json()
            config = captured["config"]

            self.assertEqual(config.article_provider, "mock")
            self.assertEqual(config.opportunity_provider, "mock")
            self.assertEqual(config.article_prompt, "Write about logistics automation.")
            self.assertIsNone(config.top_n)
            self.assertEqual(config.body_max_words, 120)
            self.assertEqual(config.selling_point_count, 2)
            self.assertTrue(config.use_cache)
            self.assertTrue(config.vlm)
            self.assertTrue(config.sender_pdf.exists())
            self.assertTrue(config.receiver_pdf.exists())
            self.assertEqual(payload["status"], "completed")
            self.assertEqual(payload["pair"], "sap-dhl")
            self.assertEqual(payload["articles"][0]["article_json"]["article"]["headline"], "Automation for Logistics")
            self.assertIn("/artifacts/runs/sap-dhl/", payload["articles"][0]["article_json"]["assets"][0]["url"])
            self.assertEqual(payload["asset_catalogs"]["top_assets"]["data"]["asset_count"], 1)

    def test_generate_article_auto_mode_uses_top_n_and_ignores_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            captured: dict[str, PipelineRunConfig] = {}

            def fake_run(config: PipelineRunConfig, **_kwargs: object) -> PipelineRunResult:
                captured["config"] = config
                run_dir = pipeline_run_dir(config.normalized())
                write_fake_run(run_dir=run_dir, config=config)
                now = datetime.now(UTC)
                return PipelineRunResult(
                    status="completed",
                    run_dir=run_dir,
                    manifest_path=run_dir / "manifest.json",
                    started_at=now,
                    completed_at=now,
                    stages=(),
                    outputs={},
                    warnings=(),
                    duration_seconds=0.1,
                )

            with patch.object(api_main, "RUNS_ROOT", tmp_dir / "runs"), patch.object(
                api_main, "UPLOADS_ROOT", tmp_dir / "uploads"
            ), patch.object(api_main, "run_b2b_pipeline", fake_run):
                client = TestClient(api_main.app)
                response = client.post(
                    "/api/generate-article",
                    data={
                        "sender_id": "SAP",
                        "receiver_id": "DHL",
                        "article_mode": "auto",
                        "auto_article_count": "5",
                        "prompt": "This should be ignored in auto mode.",
                        "article_provider": "mock",
                        "opportunity_provider": "mock",
                    },
                    files={
                        "sender_pdf": ("sender.pdf", b"%PDF-1.4 sender", "application/pdf"),
                        "receiver_pdf": ("receiver.pdf", b"%PDF-1.4 receiver", "application/pdf"),
                    },
                )

            self.assertEqual(response.status_code, 200, response.text)
            config = captured["config"]
            self.assertEqual(config.article_prompt, "")
            self.assertEqual(config.top_n, 5)
            self.assertFalse(config.all_articles)

    def test_status_and_article_endpoints_read_existing_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            runs_root = Path(tmp_dir_name) / "runs"
            run_dir = runs_root / "sap-dhl" / "manual-run"
            write_fake_run(run_dir=run_dir)

            with patch.object(api_main, "RUNS_ROOT", runs_root):
                client = TestClient(api_main.app)
                status_response = client.get("/api/runs/sap-dhl/manual-run")
                articles_response = client.get("/api/runs/sap-dhl/manual-run/articles")

            self.assertEqual(status_response.status_code, 200, status_response.text)
            self.assertEqual(status_response.json()["status"], "completed")
            self.assertEqual(articles_response.status_code, 200, articles_response.text)
            self.assertEqual(articles_response.json()["article_index"]["data"]["article_count"], 1)
            self.assertEqual(articles_response.json()["articles"][0]["article_markdown"], "# Automation for Logistics\n")


def write_fake_run(*, run_dir: Path, config: PipelineRunConfig | None = None) -> None:
    articles_dir = run_dir / "articles"
    image_dir = run_dir / "parsed" / "sender" / "images"
    top_assets_dir = run_dir / "images"
    articles_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    top_assets_dir.mkdir(parents=True, exist_ok=True)

    image_path = image_dir / "sender-logo.png"
    image_path.write_bytes(b"fake image bytes")
    article_json = {
        "schema_name": "b2b_article_v1",
        "sender_id": "sap",
        "receiver_id": "dhl",
        "article": {
            "headline": "Automation for Logistics",
            "subheadline": "A grounded article.",
            "body_blocks": ["One.", "Two.", "Three."],
            "selling_points": ["A", "B"],
            "pull_quote": "Impact.",
            "cta": "Discuss next steps",
        },
        "assets": [
            {
                "asset_id": "sender_logo",
                "role": "sender",
                "usage": "sender_logo",
                "reason": "Brand context.",
                "path": str(image_path),
                "caption": "Sender logo",
            }
        ],
        "warnings": [],
    }
    (articles_dir / "01_automation_article.json").write_text(json.dumps(article_json), encoding="utf-8")
    (articles_dir / "01_automation_article.md").write_text("# Automation for Logistics\n", encoding="utf-8")
    (articles_dir / "article_index.json").write_text(
        json.dumps({"schema_name": "b2b_article_index_v1", "article_count": 1, "articles": []}),
        encoding="utf-8",
    )
    (top_assets_dir / "top_assets.json").write_text(
        json.dumps(
            {
                "schema_name": "top_visual_assets_v1",
                "asset_count": 1,
                "assets": [{"asset_id": "sender_logo", "role": "sender", "path": str(image_path)}],
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_name": "b2b_pipeline_manifest_v1",
                "status": "completed",
                "timing": {"total_duration": "0.1s", "stages": []},
                "inputs": {
                    "sender_id": config.sender_id if config else "sap",
                    "receiver_id": config.receiver_id if config else "dhl",
                },
                "warnings": [],
                "error": "",
            }
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    unittest.main()
