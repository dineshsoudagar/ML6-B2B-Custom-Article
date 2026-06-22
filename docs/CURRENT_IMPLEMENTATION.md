# Current Implementation: Automated Generative Marketing Collateral

## Purpose

This document summarizes the implemented prototype for Case 2: automated B2B marketing collateral generation.

The prototype currently covers the pipeline from uploaded sender/receiver PDFs to a pair-specific B2B opportunity map and layout-ready article JSON for selected opportunity topics.

The important product correction is that this system should not mainly produce generic company summaries. The useful artifact is pair-specific:

```text
What does the receiver need or struggle with?
What can the sender offer?
Which article topics credibly connect those two?
```

The implemented pipeline is therefore:

```text
sender PDF + receiver PDF
-> raw PDF parsing
-> text/table/image extraction
-> optional VLM image captioning/classification
-> deterministic sender and receiver curation
-> deterministic pair evidence packs
-> mock or Unsloth opportunity synthesis
-> validated ranked B2B opportunity map JSON
-> selected opportunity topic(s)
-> mock or Unsloth layout-ready article JSON
```

For a user-supplied article brief, the runner uses a shorter branch:

```text
sender PDF + receiver PDF
-> raw PDF parsing
-> deterministic sender and receiver curation
-> human prompt + selected curated evidence
-> one mock or Unsloth layout-ready article JSON
```

## Challenge Recap

Customer C is a marketing automation agency that manually creates personalized B2B newsletters and brochures. A sender company, for example an AI software vendor, wants to target a receiver company, for example a logistics company.

The manual process requires:

- researching both companies
- identifying receiver challenges and sender capabilities
- writing custom B2B articles
- collecting logos and visual context
- fitting text and images into strict publishing templates

The challenge requires a technical design and a lightweight backend prototype with two endpoints:

- upload PDFs as context for a sender or receiver company
- generate a short tailored article as structured JSON for a sender/receiver pair

The current implementation does not yet expose the FastAPI endpoints. It implements the core evidence pipeline and the final structured article JSON step needed before those endpoints are useful.

## Current Status

Implemented:

- optional web-to-PDF utility for generating test PDFs from public company websites
- raw sender and receiver PDF parsing with Docling
- batch parsing controls for large PDFs
- image extraction from PDFs
- parsed image catalog files for quick review
- optional local VLM image captioning/classification
- deterministic company context curation for sender and receiver roles
- combined top visual asset catalog for sender/receiver pairs
- local receiver intelligence enrichment as a supporting experiment
- pair-level B2B opportunity mapping
- mock provider for deterministic testing
- OpenAI-compatible Unsloth provider for local LLM synthesis
- validation and normalization of LLM opportunity output
- final article JSON schema and validator
- article JSON generation from selected opportunity topics
- article body/layout constraints from CLI
- receiver-facing article selling point block with configurable bullet count and word cap
- deterministic logo/supporting-image enforcement for articles
- article contact extraction with placeholder fallback
- mock and OpenAI-compatible Unsloth article providers
- per-topic article JSON, pamphlet-style Markdown preview, prompt, and index artifacts
- human-prompt article mode that skips automatic opportunity mapping and produces one tailored article
- unified PDF-to-article pipeline runner with a self-contained run folder
- verbose CLI progress with tqdm for long-running stages and loops
- run timing statistics in CLI output and `manifest.json`
- logos-first top asset catalogs with optional Unsloth ranking for supporting visuals
- run manifest with stage status, outputs, warnings, and failure state
- unit tests for key pipeline behavior

Not yet implemented:

- FastAPI upload endpoint
- FastAPI article generation endpoint
- broader template registry beyond `newsletter_v1`
- persistent database or vector store
- production cloud deployment

The honest current claim is:

```text
Implemented: PDF ingestion helpers -> parsing -> curation -> pair opportunity mapping -> layout-ready article JSON.
Next: wrap the working pipeline with API endpoints and persistence.
```

## High-Level Architecture

The design separates deterministic extraction from generative synthesis.

```text
PDF input
  |
  v
Docling parser
  |
  v
Raw parsed evidence
  |
  v
Deterministic company curator
  |
  v
Curated sender/receiver profiles
  |
  v
Deterministic pair evidence pack builder
  |
  v
Local LLM synthesis with Unsloth or deterministic mock
  |
  v
Validated opportunity map JSON
  |
  v
Selected topic evidence retrieval
  |
  v
Local LLM article generation with Unsloth or deterministic mock
  |
  v
Validated layout-ready article JSON
```

When `--article-prompt` or `--article-prompt-file` is provided, the opportunity map branch is skipped. The prompt is converted into a synthetic one-topic article request using selected sender and receiver evidence IDs, which is the service path intended for the later FastAPI/Web UI endpoint.

The main architectural principle is: do not let the LLM freely browse or summarize the full raw document. The LLM receives selected evidence packs with stable evidence IDs. This keeps generation grounded and auditable.

## Repository Structure

Relevant files:

```text
auto-genai-marketing/
  app/
    schemas/
      pdf_context.py
      company_profile.py
      company_intelligence.py
      web_context.py
      b2b_opportunity.py
      b2b_article.py
    services/
      docling_pdf_parser.py
      vlm_image_parser.py
      company_context_curator.py
      receiver_intelligence_enricher.py
      web_scraper.py
      context_pdf_builder.py
      b2b_opportunity_matcher.py
      b2b_article_generator.py
      b2b_pipeline_runner.py
      visual_asset_catalog.py
  tools/
    parse_context_pdf.py
    parse_sender_pdf.py
    parse_receiver_pdf.py
    curate_company_context.py
    enrich_receiver_intelligence.py
    match_b2b_opportunities.py
    generate_articles.py
    run_b2b_pipeline.py
    web_to_pdf.py
  tests/
    test_docling_pdf_parser.py
    test_vlm_image_parser.py
    test_company_context_curator.py
    test_receiver_intelligence_enricher.py
    test_b2b_opportunity_matcher.py
    test_b2b_article_generator.py
    test_b2b_pipeline_runner.py
    test_visual_asset_catalog.py
```

Generated artifacts are intentionally ignored by git:

```text
data/generated/
data/parsed/
data/curated/
data/enriched/
data/matched/
data/articles/
data/runs/
```

## Stage 0: Optional Web-To-PDF Test Data Utility

The web-to-PDF utility can crawl a public company website and generate a PDF dump.

Example:

```bash
python -m tools.web_to_pdf --url https://ml6.eu/en/ --company-id ml6 --role receiver --out data/generated/ml6_receiver.pdf --max-pages 100 --max-images 100 --timeout 10
```

What it does:

- crawls same-domain public HTML pages
- extracts useful text from pages
- downloads supported images up to a configured cap
- writes a readable PDF with source URL references
- embeds visual assets when available

What it deliberately does not do:

- it does not replace uploaded PDF ingestion
- it does not become part of the required production flow
- it does not use browser automation or JavaScript rendering

Reason for this boundary:

The ML6 challenge specifies context PDFs as input. The scraper is only a data-generation/testing helper. The required pipeline remains:

```text
scraped website -> generated PDF -> normal PDF ingestion path
```

## Stage 1: Raw PDF Parsing

PDF parsing is implemented with Docling because the input PDFs may contain text, images, and tables.

Sender parse example:

```bash
python -m tools.parse_sender_pdf --pdf data/pairs/sap-dhl/01_sap_business_ai_jx_202403.pdf --company-id sap --out-dir data/parsed/senders
```

Receiver parse example:

```bash
python -m tools.parse_receiver_pdf --pdf data/pairs/sap-dhl/DHL-Group-2024-Annual-Report.pdf --company-id dhl --out-dir data/parsed/receivers
```

Generic parser example:

```bash
python -m tools.parse_context_pdf --pdf data/pairs/sap-dhl/01_sap_business_ai_jx_202403.pdf --company-id sap --role sender --out-dir data/parsed
```

The parser extracts:

- stable text chunks
- tables where available
- source PDF name
- page metadata when available
- section paths
- image assets
- image paths
- image source page/bounding metadata where available

Output structure:

```text
data/parsed/senders/<company_id>/<pdf_stem>/<company_id>_sender_parsed.json
data/parsed/senders/<company_id>/<pdf_stem>/<company_id>_sender_parsed.md
data/parsed/senders/<company_id>/<pdf_stem>/images.json
data/parsed/senders/<company_id>/<pdf_stem>/images/

data/parsed/receivers/<company_id>/<pdf_stem>/<company_id>_receiver_parsed.json
data/parsed/receivers/<company_id>/<pdf_stem>/<company_id>_receiver_parsed.md
data/parsed/receivers/<company_id>/<pdf_stem>/images.json
data/parsed/receivers/<company_id>/<pdf_stem>/images/
```

`images.json` is a flat review catalog with image id, role, path, short caption, source context, technical extraction notes, source page/bbox, dimensions when available, and classification source. For raw non-VLM images, the catalog does not reuse the same generic extraction description as the caption.

For large PDFs, the parser supports page batching:

```bash
python -m tools.parse_receiver_pdf --pdf data/pairs/sap-dhl/DHL-Group-2024-Annual-Report.pdf --company-id dhl --out-dir data/parsed/receivers --batch-size 25 --image-scale 1.0
```

Useful controls:

```text
--batch-size 25      pages per Docling batch
--pages 1-40,75-90  selected page ranges
--image-scale 1.0   controls rendered image resolution
--no-images         text-only diagnostic mode
--ocr               enable OCR for scanned PDFs
```

## Stage 2: Visual Asset Extraction and VLM Image Understanding

Simple image extraction is not enough for this challenge. The system needs to know whether an image is probably a logo, chart, product screenshot, people photo, icon, or another useful asset.

The parser therefore supports optional local VLM enrichment:

```bash
python -m tools.parse_sender_pdf --pdf data/pairs/sap-dhl/01_sap_business_ai_jx_202403.pdf --company-id sap --out-dir data/parsed/senders --vlm --vlm-device auto
```

VLM behavior:

- BLIP is used for image captions.
- CLIP zero-shot classification is used for image type labels.
- CUDA is used when available with `--vlm-device auto`.
- The user can force GPU usage with `--vlm-device cuda` or `--vlm-device cuda:0`.
- `--vlm-max-images N` can be used for smoke tests.
- `--vlm-no-classifier` can be used to caption only.

Why this matters:

The later article/template stage needs visual assets. Guessing logos from image size or filename is weak. VLM captions and classifications provide better metadata while still preserving source paths and evidence references.

## Stage 3: Deterministic Company Context Curation

The raw parser output is too noisy for article generation. The curation step transforms parsed evidence into role-specific company profiles.

Sender curation:

```bash
python -m tools.curate_company_context --parsed-json data/parsed/senders/sap/01-sap-business-ai-jx-202403/sap_sender_parsed.json --out-dir data/curated
```

Receiver curation:

```bash
python -m tools.curate_company_context --parsed-json data/parsed/receivers/dhl/dhl-group-2024-annual-report/dhl_receiver_parsed.json --out-dir data/curated
```

Sender curation categories:

- offerings
- use cases
- value propositions
- technologies
- proof points
- governance
- visual assets

Receiver curation categories:

- challenges
- operations
- strategy initiatives
- technologies
- sustainability
- financials
- visual assets

Output:

```text
data/curated/senders/<company_id>/<pdf_stem>/<company_id>_sender_curated.json
data/curated/senders/<company_id>/<pdf_stem>/<company_id>_sender_curated.md

data/curated/receivers/<company_id>/<pdf_stem>/<company_id>_receiver_curated.json
data/curated/receivers/<company_id>/<pdf_stem>/<company_id>_receiver_curated.md
```

The curator is deterministic. It:

- removes obvious boilerplate
- deduplicates repeated evidence
- ranks evidence by category relevance
- preserves source references
- keeps page metadata when available
- carries visual asset captions/classifications forward
- avoids making unsupported claims

This is the handoff point from raw document parsing to business reasoning.

## Stage 4: Receiver Intelligence Enrichment

Receiver intelligence enrichment was implemented as an intermediate experiment.

Command with mock provider:

```bash
python -m tools.enrich_receiver_intelligence --curated-json data/curated/receivers/dhl/dhl-group-2024-annual-report/dhl_receiver_curated.json --provider mock --out-dir data/enriched/receivers
```

Command with Ollama:

```bash
python -m tools.enrich_receiver_intelligence --curated-json data/curated/receivers/dhl/dhl-group-2024-annual-report/dhl_receiver_curated.json --provider ollama --model qwen3.5:9b --max-evidence-per-section 1 --max-assets 1 --num-ctx 8192 --timeout 300 --out-dir data/enriched/receivers
```

This creates:

```text
data/enriched/receivers/<company_id>/<pdf_stem>/<company_id>_receiver_intelligence.json
data/enriched/receivers/<company_id>/<pdf_stem>/<company_id>_receiver_intelligence.md
```

Important strategic correction:

Receiver intelligence is useful, but it is not the main product path. If the goal is personalized B2B collateral, the core artifact must connect sender and receiver. Single-company enrichment can support later summaries, but it should not replace pair-level matching.

## Stage 5: Pair-Level B2B Opportunity Mapping

This is the most important implemented step.

Input:

```text
sender_curated.json + receiver_curated.json
```

Output:

```text
ranked pair-specific opportunity map JSON
```

Mock command:

```bash
python -m tools.match_b2b_opportunities --sender-curated data/curated/senders/sap/01-sap-business-ai-jx-202403/sap_sender_curated.json --receiver-curated data/curated/receivers/dhl/dhl-group-2024-annual-report/dhl_receiver_curated.json --provider mock --out-dir data/matched
```

Unsloth command:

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

Generated files:

```text
data/matched/sap-dhl/sap_dhl_opportunity_map.json
data/matched/sap-dhl/sap_dhl_opportunity_map.md
data/matched/sap-dhl/prompt.txt
```

## How Opportunity Mapping Works

The matcher first builds deterministic evidence packs. It does this before calling the LLM.

Receiver-side categories:

- challenges
- operations
- strategy initiatives
- technologies
- sustainability
- financials

Sender-side categories:

- offerings
- use cases
- value propositions
- technologies
- proof points
- governance

Example pairings:

```text
receiver challenges     -> sender offerings, use cases, value propositions
receiver operations     -> sender offerings, use cases, technologies
receiver strategy       -> sender offerings, technologies, proof points
receiver technologies   -> sender technologies, governance
receiver sustainability -> sender governance, technologies, value propositions
receiver financials     -> sender value propositions, proof points
```

Each evidence pack contains:

- pack ID
- sender evidence IDs
- receiver evidence IDs
- sender categories
- receiver categories
- extracted sender terms
- extracted receiver terms
- deterministic score

The deterministic score considers:

- receiver category importance
- sender category relevance
- keyword overlap
- evidence strength
- asset availability

Then the LLM receives only these selected evidence packs. It is asked to synthesize exactly 10 ranked opportunity topics.

## Opportunity Map Schema

The pair-level report contains:

```text
sender_id
receiver_id
generated_at
provider
model
sender_source_pdf
receiver_source_pdf
evidence_packs
opportunity_topics
warnings
schema_name
```

Each opportunity topic contains:

```text
topic_id
rank
selected_for_article
title
receiver_problem
sender_capability
business_impact
why_now
article_angle
sender_evidence_ids
receiver_evidence_ids
recommended_sender_assets
recommended_receiver_assets
score
confidence
evidence_pack_id
```

Rules:

- exactly 10 topics are produced
- ranks 1-5 are marked `selected_for_article=true`
- ranks 6-10 are reserve topics
- every topic must keep at least one valid sender evidence ID
- every topic must keep at least one valid receiver evidence ID
- invalid evidence IDs are removed
- invalid asset IDs are removed
- weak topics are dropped or replaced from deterministic packs

This makes the output usable for the next article generation step.

## Stage 6: Article JSON Generation

The article generator turns selected opportunity topics into layout-ready article JSON. By default it generates articles for topics where:

```text
selected_for_article=true
```

For the SAP/DHL map this means ranks 1-5.

Mock command:

```bash
python -m tools.generate_articles --opportunity-map data/matched/sap-dhl/sap_dhl_opportunity_map.json --sender-curated data/curated/senders/sap/01-sap-business-ai-jx-202403/sap_sender_curated.json --receiver-curated data/curated/receivers/dhl/dhl-group-2024-annual-report/dhl_receiver_curated.json --provider mock --out-dir data/articles
```

Unsloth command:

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

Generated files:

```text
data/articles/<sender>-<receiver>/<rank>_<topic>_article.json
data/articles/<sender>-<receiver>/<rank>_<topic>_article.md
data/articles/<sender>-<receiver>/prompt_<rank>_<topic>.txt
data/articles/<sender>-<receiver>/article_index.json
```

The article schema contains:

```text
template_id
sender_id
receiver_id
topic_id
topic_rank
topic_title
provider
model
article.headline
article.subheadline
article.body_blocks
article.pull_quote
article.cta
assets
contact
sources
layout_constraints
warnings
schema_name
```

Validation behavior:

- selected source evidence IDs must come from the chosen topic
- invalid model-cited sender or receiver evidence IDs are removed
- invalid asset IDs are removed
- sender and receiver logos are enforced when available
- supporting images are added up to the configured count when available
- fallback first-page visual assets are warning-marked when used as logos
- contact info is extracted from sender evidence or filled with marked placeholders
- missing source IDs are filled from the selected opportunity topic
- missing body blocks are filled from grounded fallback text
- headline, subheadline, body, pull quote, and CTA word limits are enforced
- model caveats are preserved in `warnings`

The Markdown preview renders selected images directly and follows a fixed pamphlet-style structure: logo row, headline/subheadline, hero/supporting image, body blocks, pull quote, CTA, contact block, source list, and selected asset list.

## Stage 7: Unified Pipeline Runner

The unified runner executes the implemented pipeline from two PDFs through final article JSON files.

Command:

```powershell
python -m tools.run_b2b_pipeline `
  --sender-pdf data\pairs\sap-dhl\01_sap_business_ai_jx_202403.pdf `
  --receiver-pdf data\pairs\sap-dhl\DHL-Group-2024-Annual-Report.pdf `
  --sender-id sap `
  --receiver-id dhl `
  --opportunity-provider unsloth `
  --article-provider unsloth `
  --write-prompts
```

Default output:

```text
data/runs/<sender>-<receiver>/<run-id>/
  manifest.json
  parsed/
    sender/
      images.json
    receiver/
      images.json
  images/
    sender_images.json
    receiver_images.json
    top_assets.json
  curated/
    sender/
    receiver/
  matched/
  articles/
```

Behavior:

- creates one self-contained run folder
- prints timestamped progress updates by default
- uses tqdm for pipeline stages, Docling batches, VLM image enrichment, article prompt writes, article generation, and article file writes
- supports `--quiet` for script-friendly output
- writes parsed image catalogs after each parse stage
- writes a top combined visual asset catalog after curation under `images/top_assets.json`
- pins sender and receiver logo assets first; first-page fallbacks are warning-marked when true logos are unavailable
- optionally uses Unsloth to rank supporting images from metadata/source context, with deterministic fallback
- writes `manifest.json` before and after every stage
- stops immediately on the first failed stage
- records partial outputs and failure details in the manifest
- refuses to overwrite an existing run folder unless `--force` is passed
- verifies `--force` only deletes the exact run folder under the configured output root

## LLM Provider Design

The matcher and article generator both support two providers:

```text
mock
unsloth
```

The `mock` provider is for deterministic testing. It proves the pipeline shape, validation, output files, and ranking behavior. It does not produce polished topic or article language.

The `unsloth` provider calls a local OpenAI-compatible endpoint:

```text
POST http://localhost:8888/v1/chat/completions
```

The request uses:

```text
Authorization: Bearer $UNSLOTH_API_KEY
enable_thinking: false
reasoning_effort: none
temperature: 0.1
max_completion_tokens: 8192
```

The opportunity matcher CLI currently defaults to `8192` completion tokens because 4096 was too small for reliable 10-topic JSON output from the local GGUF model. The article generator defaults to `4096` completion tokens per article. If malformed opportunity JSON still appears, use a smaller prompt:

```text
--max-evidence-per-pack 2 --max-completion-tokens 8192
```

Both generators try function/tool calling first. If the endpoint does not accept tool calling, they fall back to JSON-only prompting and validation.

The API key is read from the environment. It is not hardcoded.

## Why The Design Is Grounded

The main hallucination risk in this challenge is letting the LLM write broad marketing claims after seeing a large PDF dump.

This implementation reduces that risk in several ways:

- PDFs are parsed into explicit evidence records.
- Evidence records keep source and page metadata when available.
- Company curation is deterministic.
- Pair matching uses deterministic evidence packs before the LLM call.
- The LLM receives bounded evidence, not the whole document.
- The output must cite sender and receiver evidence IDs.
- Invalid references are removed.
- Topics without evidence are dropped.
- Article generation retrieves only the selected topic's cited curated evidence.
- Article outputs include structured source snippets and selected assets.
- Final outputs include warnings when cleanup or model caveats occurred.

The LLM is used for synthesis, not as the source of truth.

## Example SAP/DHL Demo Flow

Preferred one-command run:

```powershell
python -m tools.run_b2b_pipeline `
  --sender-pdf data\pairs\sap-dhl\01_sap_business_ai_jx_202403.pdf `
  --receiver-pdf data\pairs\sap-dhl\DHL-Group-2024-Annual-Report.pdf `
  --sender-id sap `
  --receiver-id dhl `
  --opportunity-provider unsloth `
  --article-provider unsloth `
  --body-max-words 350 `
  --asset-catalog-limit 20 `
  --write-prompts
```

Inspect:

```text
data/runs/sap-dhl/<run-id>/manifest.json
data/runs/sap-dhl/<run-id>/articles/article_index.json
```

Manual step-by-step diagnostic flow:

1. Parse SAP sender PDF:

```bash
python -m tools.parse_sender_pdf --pdf data/pairs/sap-dhl/01_sap_business_ai_jx_202403.pdf --company-id sap --out-dir data/parsed/senders --vlm --vlm-device auto
```

2. Parse DHL receiver PDF:

```bash
python -m tools.parse_receiver_pdf --pdf data/pairs/sap-dhl/DHL-Group-2024-Annual-Report.pdf --company-id dhl --out-dir data/parsed/receivers --batch-size 25 --image-scale 1.0 --vlm --vlm-device auto
```

3. Curate SAP:

```bash
python -m tools.curate_company_context --parsed-json data/parsed/senders/sap/01-sap-business-ai-jx-202403/sap_sender_parsed.json --out-dir data/curated
```

4. Curate DHL:

```bash
python -m tools.curate_company_context --parsed-json data/parsed/receivers/dhl/dhl-group-2024-annual-report/dhl_receiver_parsed.json --out-dir data/curated
```

5. Generate opportunity map:

```bash
python -m tools.match_b2b_opportunities --sender-curated data/curated/senders/sap/01-sap-business-ai-jx-202403/sap_sender_curated.json --receiver-curated data/curated/receivers/dhl/dhl-group-2024-annual-report/dhl_receiver_curated.json --provider mock --out-dir data/matched
```

6. Inspect:

```text
data/matched/sap-dhl/sap_dhl_opportunity_map.md
data/matched/sap-dhl/sap_dhl_opportunity_map.json
data/matched/sap-dhl/prompt.txt
```

7. Generate selected article JSON files with Unsloth:

```powershell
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

8. Inspect:

```text
data/articles/sap-dhl/article_index.json
data/articles/sap-dhl/01_automate-replenishment-to-offset-labor-shortages_article.json
```

## Testing Status

The latest test run passed:

```text
Ran 41 tests
OK
```

Covered behavior includes:

- URL filtering for same-domain web crawling
- text cleaning for web extraction
- PDF creation from synthetic web context
- parser artifact creation
- VLM helper behavior
- company curation behavior
- receiver intelligence enrichment behavior
- B2B evidence pack generation
- role validation for sender/receiver curated profiles
- invalid LLM evidence ID removal
- invalid asset ID removal
- exactly 10 opportunity topics from mock provider
- top 5 topics marked as article candidates
- article topic selection
- article prompt payload evidence and asset resolution
- article JSON generation from the mock provider
- invalid article evidence and asset reference removal
- layout word-limit enforcement
- unified pipeline stage ordering and folder layout
- pipeline manifest success and failure recording
- safe rerun behavior for existing run folders
- unified pipeline CLI argument defaults and selection flags

## Presentation Narrative

A concise way to explain the system:

```text
The system does not ask an LLM to blindly summarize two PDFs.
It first converts PDFs into grounded evidence, curates that evidence into role-specific company profiles, then constructs pair-specific evidence packs linking receiver needs to sender capabilities.
Only after that does the LLM synthesize ranked opportunity topics, and every topic is validated against the original evidence IDs.
```

The strongest presentation message:

```text
This is not marketing fluff generation.
It is a grounded B2B evidence pipeline where the LLM is constrained to synthesize from validated sender and receiver context.
```

## Slide Outline

Suggested 15-minute presentation structure:

1. Problem
   - manual B2B collateral creation is slow, repetitive, and hard to scale
   - current process mixes research, writing, asset gathering, and layout fitting

2. Required Input/Output
   - input: sender and receiver context PDFs
   - output: structured JSON for a predefined layout template
   - optional scraper is only for test PDF generation

3. Core Design Principle
   - deterministic evidence first
   - LLM synthesis second
   - validation always

4. Pipeline
   - PDF parsing
   - image extraction and VLM classification
   - company curation
   - pair evidence packs
   - opportunity map generation
   - article JSON generation

5. Grounding And Traceability
   - stable evidence IDs
   - page/source references
   - visual asset IDs
   - invalid reference pruning

6. Local LLM Strategy
   - mock provider for tests
   - Unsloth endpoint for local synthesis
   - environment-based API key
   - JSON/tool-call validation

7. Current Demo
   - SAP sender PDF
   - DHL receiver PDF
   - generated opportunity map
   - top 5 generated article JSON files

8. What Remains
   - API endpoints
   - persistence and storage lookup
   - cloud architecture

## Design Tradeoffs

### Why not scrape websites directly in production?

The task asks for PDF context ingestion. Website scraping is useful for generating test PDFs, but making it the production path would violate the main requirement and introduce crawling reliability issues.

### Why not do single-company enrichment first?

Single-company enrichment can be useful, but it does not solve the B2B matching problem. The marketing article needs the bridge between sender and receiver. Pair-level opportunity mapping is the correct center of gravity.

### Why deterministic curation before LLM?

Large PDFs contain repeated text, boilerplate, legal content, and irrelevant sections. Deterministic curation reduces noise before the LLM sees the data.

### Why validate LLM evidence IDs?

If the LLM cites non-existent evidence, the output is not grounded. The validator removes invalid references and drops weak topics.

### Why keep a mock provider?

The mock provider makes tests deterministic and lets the pipeline run without local LLM availability. It is not intended to produce final marketing-quality language.

## Next Implementation Steps

Priority order:

1. Add FastAPI endpoint for PDF upload.
2. Add FastAPI endpoint for article generation.
3. Add a simple storage abstraction for parsed profiles, opportunity reports, and generated articles.
4. Add template registry support for multiple article layouts.
5. Prepare cloud architecture diagram for AWS, GCP, or Azure.

The next code step should not be more enrichment or offline script work. It should be:

```text
working pipeline -> API boundary -> persisted retrievable artifacts
```

## Cloud Architecture Direction

A reasonable cloud architecture for the final design:

```text
Client
  -> FastAPI service
  -> Object storage for PDFs and images
  -> Document parsing worker
  -> Metadata database for parsed profiles and evidence IDs
  -> Optional vector index for retrieval
  -> LLM gateway for opportunity/article generation
  -> JSON validator
  -> structured layout JSON response
```

AWS version:

- S3 for uploaded PDFs, extracted images, and generated artifacts
- ECS/Fargate or EKS for FastAPI and workers
- SQS for async parsing jobs
- RDS/PostgreSQL for metadata and evidence records
- OpenSearch or pgvector for retrieval if needed
- Bedrock or self-hosted LLM endpoint for generation
- CloudWatch for logs and metrics

GCP version:

- Cloud Storage for PDFs and assets
- Cloud Run or GKE for FastAPI and workers
- Pub/Sub for async jobs
- Cloud SQL/PostgreSQL for metadata
- Vertex AI or self-hosted model endpoint for generation

Azure version:

- Blob Storage for PDFs and assets
- Azure Container Apps or AKS for FastAPI and workers
- Service Bus for async jobs
- Azure Database for PostgreSQL for metadata
- Azure AI Foundry or self-hosted model endpoint for generation

## Current Limitations

The current implementation is useful but not complete.

Known limitations:

- no API layer yet
- no persistent database yet
- no vector retrieval layer yet
- no production auth, rate limits, or observability
- mock provider output is structurally useful but not presentation-quality text
- Unsloth quality depends on the local endpoint and model behavior

The key risk is now shifting goalposts into more offline scripts while avoiding the actual product boundary. The pipeline is good enough to wrap with FastAPI endpoints and a minimal storage abstraction.
