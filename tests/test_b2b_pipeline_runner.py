from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from app.services.b2b_pipeline_runner import (
    B2BPipelineRunError,
    PipelineDependencies,
    PipelineRunConfig,
    pipeline_run_dir,
    run_b2b_pipeline,
)
from tools.run_b2b_pipeline import config_from_args, parse_args


class B2BPipelineRunnerTests(unittest.TestCase):
    def test_successful_run_writes_expected_layout_and_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            calls: list[str] = []
            config = sample_config(tmp_dir, write_prompts=False)

            result = run_b2b_pipeline(config, dependencies=fake_dependencies(calls))

            self.assertEqual(result.status, "completed")
            self.assertEqual(
                calls,
                [
                    "parse_sender",
                    "parse_receiver",
                    "curate_sender",
                    "curate_receiver",
                    "match",
                    "articles",
                ],
            )
            run_dir = pipeline_run_dir(config.normalized())
            self.assertEqual(result.run_dir, run_dir)
            self.assertTrue((run_dir / "parsed" / "sender" / "sap_sender_parsed.json").exists())
            self.assertTrue((run_dir / "parsed" / "sender" / "images.json").exists())
            self.assertTrue((run_dir / "parsed" / "receiver" / "images.json").exists())
            self.assertTrue((run_dir / "images" / "sender_images.json").exists())
            self.assertTrue((run_dir / "images" / "receiver_images.json").exists())
            self.assertTrue((run_dir / "images" / "top_assets.json").exists())
            self.assertTrue((run_dir / "curated" / "receiver" / "dhl_receiver_curated.json").exists())
            self.assertTrue((run_dir / "matched" / "sap_dhl_opportunity_map.json").exists())
            self.assertTrue((run_dir / "articles" / "article_index.json").exists())

            manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "completed")
            self.assertEqual([stage["name"] for stage in manifest["stages"]], [stage.name for stage in result.stages])
            self.assertIn("timing", manifest)
            self.assertGreaterEqual(manifest["timing"]["total_seconds"], 0)
            self.assertEqual(len(manifest["timing"]["stages"]), len(result.stages))
            self.assertTrue(all("duration_seconds" in stage for stage in manifest["stages"]))
            self.assertTrue(all("duration_seconds" in stage for stage in manifest["timing"]["stages"]))
            self.assertTrue(manifest["outputs"]["parse_sender"]["images_json"].endswith("images.json"))
            self.assertTrue(manifest["outputs"]["parse_sender"]["run_images_json"].endswith("sender_images.json"))
            self.assertTrue(manifest["outputs"]["curate_receiver"]["top_asset_catalog"].endswith("top_assets.json"))
            self.assertIn("match warning", manifest["warnings"])
            self.assertIn("article warning", manifest["warnings"])

    def test_failure_stops_later_stages_and_writes_failed_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            calls: list[str] = []
            config = sample_config(tmp_dir, write_prompts=False)
            dependencies = fake_dependencies(calls, fail_parse_receiver=True)

            with self.assertRaises(B2BPipelineRunError) as error_context:
                run_b2b_pipeline(config, dependencies=dependencies)

            result = error_context.exception.result
            self.assertIsNotNone(result)
            assert result is not None
            self.assertEqual(result.status, "failed")
            self.assertEqual(calls, ["parse_sender", "parse_receiver"])
            manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "failed")
            self.assertIn("timing", manifest)
            self.assertGreaterEqual(manifest["timing"]["total_seconds"], 0)
            self.assertEqual(manifest["stages"][-1]["name"], "parse_receiver")
            self.assertEqual(manifest["stages"][-1]["status"], "failed")
            self.assertIn("receiver parse failed", manifest["error"])

    def test_prompt_mode_skips_opportunity_mapping_and_writes_prompt_request(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            calls: list[str] = []
            config = PipelineRunConfig(
                **{
                    **sample_config(tmp_dir, write_prompts=False).to_dict(),
                    "article_prompt": "Write a tailored article about logistics workforce pressure.",
                    "prompt_evidence_count": 2,
                }
            )

            result = run_b2b_pipeline(config, dependencies=fake_dependencies(calls))

            self.assertEqual(result.status, "completed")
            self.assertEqual(
                calls,
                [
                    "parse_sender",
                    "parse_receiver",
                    "curate_sender",
                    "curate_receiver",
                    "prompt_articles",
                ],
            )
            run_dir = pipeline_run_dir(config.normalized())
            self.assertFalse((run_dir / "matched").exists())
            self.assertTrue((run_dir / "articles" / "prompt_request.json").exists())
            self.assertTrue((run_dir / "articles" / "article_index.json").exists())
            manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(
                [stage["name"] for stage in manifest["stages"]],
                ["parse_sender", "parse_receiver", "curate_sender", "curate_receiver", "generate_prompt_article"],
            )
            self.assertEqual(manifest["outputs"]["generate_prompt_article"]["generation_mode"], "human_prompt")
            self.assertIn("prompt article warning", manifest["warnings"])

    def test_second_run_reuses_cached_parse_and_curated_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            (tmp_dir / "sender.pdf").write_bytes(b"%PDF-1.4 same sender")
            (tmp_dir / "receiver.pdf").write_bytes(b"%PDF-1.4 same receiver")
            calls: list[str] = []
            first_config = sample_config(tmp_dir, write_prompts=False)

            first_result = run_b2b_pipeline(first_config, dependencies=fake_dependencies(calls))

            self.assertEqual(first_result.status, "completed")
            self.assertIn("parse_sender", calls)
            second_calls: list[str] = []
            second_config = PipelineRunConfig(
                **{
                    **first_config.to_dict(),
                    "run_id": "second-run",
                    "article_prompt": "Write a new prompt over the same PDFs.",
                    "prompt_evidence_count": 2,
                }
            )

            second_result = run_b2b_pipeline(second_config, dependencies=fake_dependencies(second_calls))

            self.assertEqual(second_result.status, "completed")
            self.assertEqual(second_calls, ["prompt_articles"])
            manifest = json.loads(second_result.manifest_path.read_text(encoding="utf-8"))
            self.assertTrue(manifest["outputs"]["parse_sender"]["cache_hit"])
            self.assertTrue(manifest["outputs"]["parse_receiver"]["cache_hit"])
            self.assertTrue(manifest["outputs"]["curate_sender"]["cache_hit"])
            self.assertTrue(manifest["outputs"]["curate_receiver"]["cache_hit"])
            self.assertEqual(manifest["outputs"]["parse_sender"]["cache_source_run"], "test-run")

    def test_existing_run_folder_requires_force(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            calls: list[str] = []
            config = sample_config(tmp_dir, write_prompts=False)
            run_dir = pipeline_run_dir(config.normalized())
            run_dir.mkdir(parents=True)
            (run_dir / "old.txt").write_text("old", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                run_b2b_pipeline(config, dependencies=fake_dependencies(calls))

            forced = PipelineRunConfig(**{**config.to_dict(), "force": True})
            result = run_b2b_pipeline(forced, dependencies=fake_dependencies(calls))

            self.assertEqual(result.status, "completed")
            self.assertFalse((run_dir / "old.txt").exists())

    def test_cli_defaults_and_selection_flags(self) -> None:
        args = parse_args(
            [
                "--sender-pdf",
                "sender.pdf",
                "--receiver-pdf",
                "receiver.pdf",
                "--sender-id",
                "sap",
                "--receiver-id",
                "dhl",
                "--rank",
                "1",
                "--topic-id",
                "topic_01",
                "--top-n",
                "3",
                "--body-max-words",
                "50",
                "--selling-point-count",
                "4",
                "--selling-point-max-words",
                "10",
                "--required-asset-count",
                "4",
                "--additional-image-count",
                "2",
                "--asset-catalog-limit",
                "10",
                "--article-prompt",
                "Write about logistics workforce pressure.",
                "--prompt-evidence-count",
                "2",
                "--no-write-prompts",
            ]
        )
        config = config_from_args(args)

        self.assertEqual(config.opportunity_provider, "unsloth")
        self.assertEqual(config.article_provider, "unsloth")
        self.assertEqual(config.out_dir, Path("data/runs"))
        self.assertEqual(config.ranks, (1,))
        self.assertEqual(config.topic_ids, ("topic_01",))
        self.assertEqual(config.top_n, 3)
        self.assertEqual(config.body_max_words, 50)
        self.assertEqual(config.selling_point_count, 4)
        self.assertEqual(config.selling_point_max_words, 10)
        self.assertEqual(config.required_asset_count, 4)
        self.assertEqual(config.additional_image_count, 2)
        self.assertEqual(config.asset_catalog_limit, 10)
        self.assertEqual(config.asset_catalog_provider, "auto")
        self.assertEqual(config.article_prompt, "Write about logistics workforce pressure.")
        self.assertEqual(config.prompt_evidence_count, 2)
        self.assertTrue(config.use_cache)
        self.assertTrue(config.vlm)
        self.assertTrue(config.verbose)
        self.assertFalse(config.write_prompts)

    def test_cli_no_vlm_disables_default_vlm_enrichment(self) -> None:
        args = parse_args(
            [
                "--sender-pdf",
                "sender.pdf",
                "--receiver-pdf",
                "receiver.pdf",
                "--sender-id",
                "sap",
                "--receiver-id",
                "dhl",
                "--no-vlm",
            ]
        )
        config = config_from_args(args)

        self.assertFalse(config.vlm)

    def test_cli_no_cache_disables_cache_reuse(self) -> None:
        args = parse_args(
            [
                "--sender-pdf",
                "sender.pdf",
                "--receiver-pdf",
                "receiver.pdf",
                "--sender-id",
                "sap",
                "--receiver-id",
                "dhl",
                "--no-cache",
            ]
        )
        config = config_from_args(args)

        self.assertFalse(config.use_cache)

    def test_cli_quiet_disables_progress(self) -> None:
        args = parse_args(
            [
                "--sender-pdf",
                "sender.pdf",
                "--receiver-pdf",
                "receiver.pdf",
                "--sender-id",
                "sap",
                "--receiver-id",
                "dhl",
                "--quiet",
            ]
        )
        config = config_from_args(args)

        self.assertFalse(config.verbose)


def sample_config(tmp_dir: Path, *, write_prompts: bool) -> PipelineRunConfig:
    return PipelineRunConfig(
        sender_pdf=tmp_dir / "sender.pdf",
        receiver_pdf=tmp_dir / "receiver.pdf",
        sender_id="sap",
        receiver_id="dhl",
        out_dir=tmp_dir / "runs",
        run_id="test-run",
        opportunity_provider="mock",
        article_provider="mock",
        vlm=False,
        write_prompts=write_prompts,
    )


def fake_dependencies(
    calls: list[str],
    *,
    fail_parse_receiver: bool = False,
) -> PipelineDependencies:
    def parse_pdf(**kwargs: object) -> SimpleNamespace:
        role = str(kwargs["role"])
        calls.append(f"parse_{role}")
        if fail_parse_receiver and role == "receiver":
            raise RuntimeError("receiver parse failed")
        return SimpleNamespace(
            company_id=kwargs["company_id"],
            role=role,
            chunks=("chunk",),
            images=(
                {
                    "image_id": f"{role}_image_1",
                    "company_id": kwargs["company_id"],
                    "path": f"parsed/{role}/images/{role}_image_1.png",
                    "caption": f"{role} image",
                    "source": {"source_pdf": f"{role}.pdf", "page_number": 1},
                },
            ),
        )

    def write_parsed(document: SimpleNamespace, output_dir: Path) -> tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / f"{document.company_id}_{document.role}_parsed.json"
        markdown_path = output_dir / f"{document.company_id}_{document.role}_parsed.md"
        json_path.write_text("{}", encoding="utf-8")
        markdown_path.write_text("# parsed", encoding="utf-8")
        return json_path, markdown_path

    def curate_from_file(parsed_json: Path, **_kwargs: object) -> SimpleNamespace:
        role = "sender" if "sender" in parsed_json.name else "receiver"
        company_id = "sap" if role == "sender" else "dhl"
        calls.append(f"curate_{role}")
        return SimpleNamespace(
            company_id=company_id,
            role=role,
            evidence=("evidence",),
            visual_assets=(
                {
                    "asset_id": f"{role}_asset_1",
                    "company_id": company_id,
                    "role": role,
                    "asset_type": "logo",
                    "selected_for": f"{role}_logo",
                    "path": f"images/{role}.png",
                    "caption": f"{company_id} logo",
                    "score": 1.0,
                    "source": {"source_pdf": f"{role}.pdf", "page_number": 1},
                },
            ),
            warnings=(f"{role} warning",),
        )

    def write_curated(profile: SimpleNamespace, output_dir: Path) -> tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / f"{profile.company_id}_{profile.role}_curated.json"
        markdown_path = output_dir / f"{profile.company_id}_{profile.role}_curated.md"
        json_path.write_text("{}", encoding="utf-8")
        markdown_path.write_text("# curated", encoding="utf-8")
        return json_path, markdown_path

    def match_opportunities_from_files(**_kwargs: object) -> SimpleNamespace:
        calls.append("match")
        return SimpleNamespace(opportunity_topics=("topic",), warnings=("match warning",))

    def write_opportunity_report(_report: SimpleNamespace, output_dir: Path) -> tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "sap_dhl_opportunity_map.json"
        markdown_path = output_dir / "sap_dhl_opportunity_map.md"
        json_path.write_text("{}", encoding="utf-8")
        markdown_path.write_text("# match", encoding="utf-8")
        return json_path, markdown_path

    def generate_articles_from_files(**_kwargs: object) -> tuple[SimpleNamespace, ...]:
        calls.append("articles")
        return (SimpleNamespace(warnings=("article warning",)),)

    def generate_prompt_article_from_files(**kwargs: object) -> tuple[SimpleNamespace, ...]:
        calls.append("prompt_articles")
        if not str(kwargs.get("article_prompt") or "").strip():
            raise AssertionError("Expected a non-empty article_prompt passed to prompt generator.")
        if kwargs.get("prompt_evidence_count") != 2:
            raise AssertionError("Unexpected prompt_evidence_count passed to prompt generator.")
        return (SimpleNamespace(warnings=("prompt article warning",)),)

    def write_article(_article: SimpleNamespace, output_dir: Path) -> tuple[Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "01_topic_article.json"
        markdown_path = output_dir / "01_topic_article.md"
        json_path.write_text("{}", encoding="utf-8")
        markdown_path.write_text("# article", encoding="utf-8")
        return json_path, markdown_path

    def write_article_index(_articles: tuple[SimpleNamespace, ...], output_dir: Path) -> Path:
        output_dir.mkdir(parents=True, exist_ok=True)
        index_path = output_dir / "article_index.json"
        index_path.write_text("{}", encoding="utf-8")
        return index_path

    return PipelineDependencies(
        parse_pdf=parse_pdf,
        write_parsed=write_parsed,
        curate_from_file=curate_from_file,
        write_curated=write_curated,
        match_opportunities_from_files=match_opportunities_from_files,
        write_opportunity_report=write_opportunity_report,
        generate_articles_from_files=generate_articles_from_files,
        generate_prompt_article_from_files=generate_prompt_article_from_files,
        write_article=write_article,
        write_article_index=write_article_index,
    )


if __name__ == "__main__":
    unittest.main()
