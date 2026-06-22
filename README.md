# Auto GenAI Marketing

## Main Case 2 Plan

The current implementation plan is pinned in:

```text
docs/TASK2_IMPLEMENTATION_PLAN.md
```

The core application target is not PDF rendering. It is:

```text
uploaded sender/receiver PDFs -> parsed evidence -> structured company profiles -> grounded article JSON
```

## Unified Pipeline Entry Point

Run the full PDF-to-article flow into one self-contained run folder:

```powershell
python -m tools.run_b2b_pipeline `
  --sender-pdf data\pairs\sap-dhl\01_sap_business_ai_jx_202403.pdf `
  --receiver-pdf data\pairs\sap-dhl\DHL-Group-2024-Annual-Report.pdf `
  --sender-id sap `
  --receiver-id dhl `
  --opportunity-provider unsloth `
  --article-provider unsloth `
  --body-max-words 350 `
  --selling-point-count 3 `
  --asset-catalog-limit 20 `
  --write-prompts
```

Default output:

```text
data/runs/<sender>-<receiver>/<run-id>/
  manifest.json
  parsed/
    sender/images.json
    receiver/images.json
  images/
    sender_images.json
    receiver_images.json
    top_assets.json
  curated/
  matched/
  articles/
```

The runner stops at article JSON/Markdown/prompt outputs. Article Markdown previews render selected image links directly and include contact info. It does not create rendered PDFs or API endpoints. If the exact run folder already exists, it fails unless `--force` is passed.
Article JSON includes a dedicated `article.selling_points` block for receiver-facing advantages, expected impact, and reasons to choose the sender. Markdown renders this as a visible "Why <receiver> Should Consider <sender>" section.

The unified runner is verbose by default: it prints timestamped stage updates and uses tqdm bars for pipeline stages, Docling batches, VLM image enrichment, article generation, prompt writes, and article file writes. Use `--quiet` when you need script-friendly output only.
Completed runs print total time and per-stage timings. `manifest.json` also contains a `timing` block with total seconds, formatted total duration, completed-stage seconds, and per-stage durations.

`images/top_assets.json` pins sender and receiver logo assets first. If no verified logo exists, it pins a first-page logo fallback and marks it as `logo_fallback=true`. Supporting images are ranked by Unsloth when `--asset-catalog-provider auto` is used with `--opportunity-provider unsloth`; otherwise deterministic ranking is used. VLM image enrichment is enabled by default so asset captions/descriptions come from pixel-level captions when available. Use `--no-vlm` only when you deliberately want faster raw extraction without image understanding.

Cache reuse is enabled by default. The runner fingerprints sender/receiver PDF bytes and stage settings, then reuses compatible parsed PDF artifacts, VLM image catalogs, curated profiles, top asset catalogs, and opportunity maps from previous completed runs for the same sender/receiver pair. Final article generation is not cached: changing only the article prompt regenerates article JSON/Markdown while skipping Docling, VLM, curation, and matching when their inputs are unchanged. Use `--no-cache` to force a clean run. Cache hits are recorded in `manifest.json` under each stage output as `cache_hit=true` and `cache_source_run=<run-id>`; PDF fingerprints are recorded under `inputs`.

## Local FastAPI UI

One-command local launcher on Windows PowerShell:

```powershell
.\launch-local.ps1 -InstallLlamaCpp -ModelPreset 12gb
```

What this does:

- creates or reuses `.venv`
- installs `requirements.txt`
- sets `UNSLOTH_API_KEY=sk-no-key-required` for the launched process
- starts `llama-server` on `http://127.0.0.1:8888/v1`
- downloads/serves the selected GGUF preset through llama.cpp when missing
- starts this FastAPI Web UI on `http://127.0.0.1:8000/`

The provider name `unsloth` in this project means "call an OpenAI-compatible local model endpoint." The reliable automated serving path is `llama-server -hf ...`, not Unsloth Studio. Unsloth Studio is useful for manual chat, but this app needs `/v1/chat/completions`.

Useful launcher variants:

```powershell
.\launch-local.ps1 -ModelPreset 12gb
.\launch-local.ps1 -MockOnly
.\launch-local.ps1 -SkipModelServer -ModelPreset 12gb
.\launch-local.ps1 -ModelPreset 12gb -GpuLayers 0
.\launch-local.ps1 -ModelPreset 24gb
.\launch-local.ps1 -ModelPreset 16gb
.\launch-local.ps1 -ModelPreset 12gb
.\launch-local.ps1 -ModelPreset 6gb
.\launch-local.ps1 -ModelVariant UD-Q4_K_XL -ModelReadyTimeoutSec 3600
.\launch-local.ps1 -ModelPreset custom -Model unsloth/Qwen3.5-2B-GGUF -ModelVariant UD-Q4_K_XL
```

Launcher model presets:

```text
24gb  -> unsloth/Qwen3.6-35B-A3B-MTP-GGUF:UD-Q4_K_M
16gb  -> unsloth/Qwen3.5-9B-GGUF:Q8_0
12gb  -> unsloth/Qwen3.5-9B-GGUF:UD-Q4_K_XL
6gb   -> unsloth/Qwen3.5-4B-GGUF:UD-Q4_K_XL
custom -> use -Model and -ModelVariant explicitly
```

There is intentionally no default model preset. Pick one explicitly, otherwise the launcher exits before installing or downloading anything. That prevents accidentally pulling the 24GB-tier model on a smaller machine.

The smaller presets trade quality for fit. They are useful for local demos and smoke tests, but the 6GB tier will be noticeably weaker on long structured JSON tasks. If output starts getting malformed, reduce evidence counts or use `mock` for opportunity mapping and reserve the local model for article copy.

First run can take a long time because the GGUF model is large. Logs are written under `data\logs\`. If `llama-server` is already running on port `8888`, the launcher reuses it. The Web UI reads `/api/config`, so the Base URL and Model fields follow the launcher preset. If you only want to test the UI shape without a local LLM, use `-MockOnly` and choose `mock` for both providers in the UI.

Run the local API and Web UI from this folder:

```powershell
python -m tools.run_api --host 127.0.0.1 --port 8000
```

Open:

```text
http://127.0.0.1:8000/
```

Main endpoints:

```text
POST /api/generate-article
GET  /api/runs/{sender_id}-{receiver_id}/{run_id}
GET  /api/runs/{sender_id}-{receiver_id}/{run_id}/articles
```

The upload endpoint accepts multipart `sender_pdf`, `receiver_pdf`, `sender_id`, `receiver_id`, `prompt`, `use_cache`, and article constraint fields. It saves uploads under `data/uploads/<sender>-<receiver>/<run-id>/`, calls `app.services.b2b_pipeline_runner.run_b2b_pipeline()` directly, writes the normal run folder under `data/runs/`, and returns the manifest, article JSON, article Markdown, and asset catalog references. Generated run artifacts are served read-only under `/artifacts/runs/...`. The Web UI exposes this as the `Reuse cache` checkbox, enabled by default.

For a human-tailored article, pass a prompt. The runner still parses and curates both PDFs, then skips automatic opportunity mapping and writes exactly one prompt-driven article:

```powershell
python -m tools.run_b2b_pipeline `
  --sender-pdf data\pairs\sap-dhl\01_sap_business_ai_jx_202403.pdf `
  --receiver-pdf data\pairs\sap-dhl\DHL-Group-2024-Annual-Report.pdf `
  --sender-id sap `
  --receiver-id dhl `
  --article-prompt "Write a concise article for DHL about using SAP Business AI to reduce manual logistics workload." `
  --article-provider unsloth `
  --prompt-evidence-count 4 `
  --write-prompts
```

Prompt mode writes `articles/prompt_request.json`, one article JSON/Markdown pair, and `articles/article_index.json`. Use `--article-prompt-file prompt.txt` when the brief is longer than a command-line sentence.

## Sender PDF Parsing

Sender PDFs are parsed into raw grounded evidence artifacts using Docling:

```bash
python -m tools.parse_sender_pdf --pdf ../example_sender_nexaai.pdf --company-id nexaai --out-dir data/parsed/senders
```

Receiver PDFs use the same extraction pipeline with receiver role metadata:

```bash
python -m tools.parse_receiver_pdf --pdf data/pairs/sap-dhl/DHL-Group-2024-Annual-Report.pdf --company-id dhl --out-dir data/parsed/receivers
```

For automation, the generic command accepts an explicit role:

```bash
python -m tools.parse_context_pdf --pdf data/pairs/sap-dhl/01_sap_business_ai_jx_202403.pdf --company-id sap --role sender --out-dir data/parsed
```

Extracted images are captioned/classified with a local Hugging Face VLM by default:

```bash
python -m tools.parse_sender_pdf --pdf data/pairs/sap-dhl/01_sap_business_ai_jx_202403.pdf --company-id sap --out-dir data/parsed/senders --vlm-device auto
```

VLM enrichment uses Florence-2 by default for detailed image captions and image OCR, with optional CLIP zero-shot image classification for asset types such as `logo`, `chart_or_diagram`, `product_screenshot`, `people_photo`, `icon`, and `table_image`. The first run may download model weights. Use `--vlm-max-images N` for a smoke test and omit it to enrich all extracted images. Use `--vlm-no-classifier` if you only want Florence captions/OCR. Use `--no-vlm` to skip VLM enrichment and keep raw Docling image extraction only.

`--vlm-device auto` uses CUDA when `torch.cuda.is_available()` is true and otherwise falls back to CPU. Use `--vlm-device cuda` or `--vlm-device cuda:0` when you want the run to fail loudly if CUDA is not visible. CUDA-enabled torch should be installed separately using the correct wheel/index for your GPU setup; `requirements.txt` does not pin a CUDA torch build.

Parser CLIs are also verbose by default and show Docling batch/VLM image progress when applicable. Add `--quiet` to suppress progress messages.

Large PDFs are parsed in Docling batches by default:

```bash
python -m tools.parse_receiver_pdf --pdf data/pairs/sap-dhl/DHL-Group-2024-Annual-Report.pdf --company-id dhl --out-dir data/parsed/receivers --batch-size 25 --image-scale 1.0 --vlm-device auto
```

Useful controls:

```bash
--batch-size 25      # pages per Docling batch; use 0 for one-pass parsing
--pages 1-40,75-90  # parse only selected 1-based pages/ranges
--image-scale 1.0   # lower memory; increase toward 2.0 for sharper VLM images
--no-images         # text-only parse when diagnosing Docling failures
--no-vlm            # skip VLM caption/classification when speed matters more than image quality
```

OCR is disabled by default to avoid unnecessary model downloads for normal text PDFs. For scanned PDFs, add:

```bash
--ocr
```

This writes:

```text
data/parsed/senders/<company_id>/<pdf_stem>/<company_id>_sender_parsed.json
data/parsed/senders/<company_id>/<pdf_stem>/<company_id>_sender_parsed.md
data/parsed/senders/<company_id>/<pdf_stem>/images.json
data/parsed/senders/<company_id>/<pdf_stem>/images/
```

The JSON artifact contains stable internal chunks with source PDF, page metadata when available, section path, kind, and text. It also records extracted picture assets with file paths, source page/bbox metadata, captions when available, VLM captions/classifications, OCR text, and image descriptions. `images.json` is the flat image review catalog for manual inspection. With `--no-vlm`, image records are marked as `raw_extracted_image`; the parser does not guess logos from geometry. Image catalogs expose one short caption and one aggregated semantic description per image so raw extraction metadata does not masquerade as visual understanding. This is intentionally raw evidence, not the final sender service profile.

The per-PDF output folder is cleaned before each parse by default to prevent stale assets. Add `--no-clean` only when you explicitly want to preserve old generated files.

## Company Context Curation

Parsed JSON is raw evidence, not yet the clean company profile used by article generation. Curate parsed artifacts into role-specific, citation-preserving company profiles:

```bash
python -m tools.curate_company_context --parsed-json data/parsed/senders/sap/01-sap-business-ai-jx-202403/sap_sender_parsed.json --out-dir data/curated
```

```bash
python -m tools.curate_company_context --parsed-json data/parsed/receivers/dhl/dhl-group-2024-annual-report/dhl_receiver_parsed.json --out-dir data/curated
```

This writes:

```text
data/curated/senders/<company_id>/<pdf_stem>/<company_id>_sender_curated.json
data/curated/senders/<company_id>/<pdf_stem>/<company_id>_sender_curated.md
data/curated/receivers/<company_id>/<pdf_stem>/<company_id>_receiver_curated.json
data/curated/receivers/<company_id>/<pdf_stem>/<company_id>_receiver_curated.md
```

The curator is deterministic structured extraction. It cleans boilerplate, ranks text evidence into role-specific sections, extracts summaries, evidence types, metrics, entities, and signal tags, deduplicates repeated visual assets such as logos, keeps image captions/classifications when available, and preserves source PDF/page references. This is the handoff artifact for opportunity mapping and article generation; it is not the final article.

## Pair-Level B2B Opportunity Mapping

The pair artifact is not a generic single-company summary. It is a sender/receiver opportunity map that connects receiver problems and priorities to sender capabilities using citation-preserving evidence IDs.

First test the matcher without an LLM:

```bash
python -m tools.match_b2b_opportunities --sender-curated data/curated/senders/sap/01-sap-business-ai-jx-202403/sap_sender_curated.json --receiver-curated data/curated/receivers/dhl/dhl-group-2024-annual-report/dhl_receiver_curated.json --provider mock --out-dir data/matched
```

For local Unsloth generation, set the key in your shell and call the OpenAI-compatible endpoint:

```powershell
$env:UNSLOTH_API_KEY="..."
python -m tools.match_b2b_opportunities `
  --sender-curated data\curated\senders\sap\01-sap-business-ai-jx-202403\sap_sender_curated.json `
  --receiver-curated data\curated\receivers\dhl\dhl-group-2024-annual-report\dhl_receiver_curated.json `
  --provider unsloth `
  --base-url http://localhost:8888/v1 `
  --model unsloth/Qwen3.6-35B-A3B-MTP-GGUF `
  --out-dir data\matched
```

If the local model returns malformed or truncated JSON, reduce prompt size first:

```powershell
python -m tools.match_b2b_opportunities `
  --sender-curated data\curated\senders\sap\01-sap-business-ai-jx-202403\sap_sender_curated.json `
  --receiver-curated data\curated\receivers\dhl\dhl-group-2024-annual-report\dhl_receiver_curated.json `
  --provider unsloth `
  --base-url http://localhost:8888/v1 `
  --model unsloth/Qwen3.6-35B-A3B-MTP-GGUF `
  --max-evidence-per-pack 2 `
  --max-completion-tokens 8192 `
  --out-dir data\matched
```

This writes:

```text
data/matched/<sender>-<receiver>/<sender>_<receiver>_opportunity_map.json
data/matched/<sender>-<receiver>/<sender>_<receiver>_opportunity_map.md
data/matched/<sender>-<receiver>/prompt.txt
```

The report contains exactly 10 ranked `opportunity_topics`; the top 5 are marked `selected_for_article=true`. Each topic must retain at least one sender evidence ID and one receiver evidence ID after validation. Invalid LLM evidence or asset references are dropped with warnings.

## Article JSON Generation

Generate layout-ready article JSON from the selected opportunity topics. By default, this uses topics where `selected_for_article=true`.

Article evidence selection is two-stage. The deterministic selector first ranks a wider sender/receiver candidate pool against the article brief using summaries, evidence type, metrics, entities, signal tags, query terms, and topic-pinned evidence. With `--provider unsloth`, the same local Unsloth model then acts as an evidence judge: it reranks that candidate pool, selects the final evidence IDs used in the article prompt, and records coverage warnings when the available evidence is weak. Hallucinated or invalid evidence IDs from the judge are rejected and the deterministic fallback is kept.

First test the article path without an LLM:

```bash
python -m tools.generate_articles --opportunity-map data/matched/sap-dhl/sap_dhl_opportunity_map.json --sender-curated data/curated/senders/sap/01-sap-business-ai-jx-202403/sap_sender_curated.json --receiver-curated data/curated/receivers/dhl/dhl-group-2024-annual-report/dhl_receiver_curated.json --provider mock --out-dir data/articles
```

For local Unsloth article generation:

```powershell
$env:UNSLOTH_API_KEY="..."
python -m tools.generate_articles `
  --opportunity-map data\matched\sap-dhl\sap_dhl_opportunity_map.json `
  --sender-curated data\curated\senders\sap\01-sap-business-ai-jx-202403\sap_sender_curated.json `
  --receiver-curated data\curated\receivers\dhl\dhl-group-2024-annual-report\dhl_receiver_curated.json `
  --provider unsloth `
  --base-url http://localhost:8888/v1 `
  --model unsloth/Qwen3.6-35B-A3B-MTP-GGUF `
  --write-prompts `
  --out-dir data\articles
```

This writes:

```text
data/articles/<sender>-<receiver>/<rank>_<topic>_article.json
data/articles/<sender>-<receiver>/<rank>_<topic>_article.md
data/articles/<sender>-<receiver>/prompt_<rank>_<topic>.txt
data/articles/<sender>-<receiver>/article_index.json
```

The article JSON includes the selected topic, constrained article slots, selected assets, contact info, normalized source evidence snippets, layout constraints, evidence-rerank warnings, and generation warnings. Invalid model-cited evidence or asset IDs are removed. Missing source references are filled from the selected topic evidence after reranking. Sender/receiver logo assets and supporting images are enforced deterministically after model output when available.

Article Markdown is a portable pamphlet-style preview with a logo row, headline/subheadline, rendered hero/supporting image links, body blocks, pull quote, CTA, contact block, sources, and selected asset list.

Article generation progress is printed by default, including selected topic generation and file writes. Add `--quiet` to suppress progress output.

Useful layout and asset controls:

```bash
--headline-max-words 12
--subheadline-max-words 24
--body-max-words 350
--body-block-count 3
--pull-quote-max-words 18
--cta-max-words 12
--required-asset-count 3
--additional-image-count 1
--asset-catalog-limit 20
--asset-catalog-provider auto   # auto, deterministic, or unsloth
--asset-catalog-timeout 120
```

Useful selection controls:

```bash
--rank 1              # generate one ranked topic
--topic-id topic_...  # generate one explicit topic id
--top-n 3             # generate top N ranked topics
--all                 # generate every opportunity topic
```

## Local LLM Receiver Intelligence

Receiver intelligence enrichment turns the curated receiver profile into structured, citation-bearing business intelligence for later B2B pitch generation.

First test without an LLM:

```bash
python -m tools.enrich_receiver_intelligence --curated-json data/curated/receivers/dhl/dhl-group-2024-annual-report/dhl_receiver_curated.json --provider mock --out-dir data/enriched/receivers
```

For local Ollama generation on this machine, use the installed `qwen3.5:9b` model first:

```bash
python -m tools.enrich_receiver_intelligence --curated-json data/curated/receivers/dhl/dhl-group-2024-annual-report/dhl_receiver_curated.json --provider ollama --model qwen3.5:9b --max-evidence-per-section 1 --max-assets 1 --num-ctx 8192 --timeout 300 --out-dir data/enriched/receivers
```

For broader extraction, increase the evidence budget gradually:

```bash
--max-evidence-per-section 4 --max-assets 4 --num-ctx 32768
```

The 27B local model can be tried with a smaller context, but do not assume it is faster just because it is larger:

```bash
python -m tools.enrich_receiver_intelligence --curated-json data/curated/receivers/dhl/dhl-group-2024-annual-report/dhl_receiver_curated.json --provider ollama --model qwen3.5:27b --max-evidence-per-section 2 --max-assets 2 --num-ctx 8192 --timeout 600 --out-dir data/enriched/receivers
```

On a 3090 Ti, `qwen3.5:27b` may spill part of the model/context to CPU at larger context sizes, which can make structured extraction much slower than `qwen3.5:9b`. Check runtime placement with:

```bash
ollama ps
```

The enrichment output is written to:

```text
data/enriched/receivers/<company_id>/<pdf_stem>/<company_id>_receiver_intelligence.json
data/enriched/receivers/<company_id>/<pdf_stem>/<company_id>_receiver_intelligence.md
```

Use `--write-prompt path/to/prompt.txt` to inspect the exact prompt sent to Ollama.

## Optional Web-To-PDF Utility

This folder contains an optional utility for generating large test PDFs from public company websites. It does not replace the required application flow. The backend should still ingest uploaded PDFs through the normal PDF context endpoint.

Required flow remains:

```text
web scrape -> generated PDF -> upload PDF endpoint -> parse/index -> generate structured article JSON
```

Run from this folder:

```bash
python -m tools.web_to_pdf --url https://example.com --company-id nexaai --role sender --out data/generated/nexaai_sender.pdf --max-pages 100 --max-images 100
```

For a realistic company-site dump:

```bash
python -m tools.web_to_pdf --url https://ml6.eu/en/ --company-id ml6 --role receiver --out data/generated/ml6_receiver.pdf --max-pages 100 --max-images 100 --timeout 10
```

The scraper crawls only same-domain HTML pages. It follows broad public company-site links, including services, products, technologies, teams, departments, customers, case studies, blogs, news, careers, contact, and history pages when present. It still skips external domains, anchors, mailto, tel, obvious auth/legal/cookie/newsletter paths, and non-HTML asset URLs.

Generated visual assets are saved under:

```text
data/generated/assets/<company_id>/
```

The generated PDF starts with a crawl inventory and then dumps the extracted text from every crawled page with source URL references. Supported images are downloaded and embedded up to the `--max-images` cap. The PDF is intended to remain compatible with PyMuPDF-style parsing via `page.get_text("text")`.

This is not a polished summary. It is a source-material dump for later parsing/indexing. The `--max-pages` and `--max-images` values are safety caps; increase them deliberately when you need broader company coverage.
