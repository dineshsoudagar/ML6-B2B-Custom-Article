# Case 2 Implementation Plan

## Objective

Build a lightweight backend prototype for automated B2B marketing collateral generation.

The system must ingest context PDFs for a sender and receiver company, extract grounded company context, and generate a short tailored article as structured JSON mapped to a predefined layout template. The prototype should prove grounded generation and layout-ready output, not full publishing automation.

For the current implementation summary and presentation notes, see:

```text
docs/CURRENT_IMPLEMENTATION.md
```

## Product Flow

1. Upload sender and receiver context PDFs.
2. Parse PDFs into raw evidence: text, tables, image references, page numbers, and source metadata.
3. Convert raw evidence into structured company profiles with citations.
4. Build pair-level opportunity topics that connect receiver problems to sender capabilities.
5. Given a generation prompt and selected opportunity topic, retrieve relevant sender offerings and receiver context.
6. Generate a layout-ready JSON article with constrained fields, selected assets, and source references.
7. Validate schema, word limits, required slots, and factual grounding.

## Core Boundary

The input PDF flow is required. The optional web-to-PDF utility only creates test input PDFs and must stay separate from the production pipeline.

The required application output is JSON, not a final rendered PDF. PDF rendering can be a later demo layer, but it is not the core acceptance target.

## Ingestion Strategy

Use Docling for initial PDF conversion because the input PDFs can contain text, images, and tables. Docling should produce a structured document/Markdown representation that we convert into our own stable internal schema.

Do not let Docling-specific objects leak into the rest of the application. The ingestion layer should output internal dataclasses such as parsed pages, chunks, tables, image assets, and source references.

Sender parsing should focus on raw evidence first:

- services and offerings
- products and platforms
- differentiators
- industries and use cases
- proof points, customers, case studies
- team/company/about/history signals
- logos and relevant visual assets
- pricing or packaging if present

Receiver parsing will later use the same raw parser but a different interpretation profile:

- business model
- services/products
- industry and operational context
- challenges, goals, constraints, departments
- relevant initiatives and technologies
- logos and useful visual assets

## Backend Shape

Required endpoints:

- `POST /contexts/{role}/{company_id}/pdfs`
  - Upload one or more PDFs for a `sender` or `receiver`.
  - Parse and persist raw evidence plus derived company profile.

- `POST /articles/generate`
  - Inputs: `sender_id`, `receiver_id`, prompt, optional template id, optional tone/constraints.
  - Retrieves relevant grounded context and returns structured layout JSON.

## Generation Strategy

Use an LLM only after deterministic ingestion. The LLM should:

- derive company profiles from evidence with citations
- synthesize pair-specific opportunity topics from deterministic sender/receiver evidence packs
- retrieve/choose relevant sender offerings and receiver context for a selected opportunity
- generate article JSON for strict layout slots
- repair invalid JSON or over-limit text

Every factual claim in generated article content should be traceable to sender or receiver evidence.

## Pair Opportunity Map

The core pair artifact is:

```text
sender_curated.json + receiver_curated.json
-> deterministic evidence packs
-> LLM-synthesized opportunity topics
-> ranked pair-level opportunity JSON
```

The opportunity map outputs 10 ranked topics. Ranks 1-5 are marked as article candidates, while ranks 6-10 remain reserve topics. Each topic must connect a receiver problem or priority to a sender capability and retain valid sender and receiver evidence IDs.

Deterministic evidence packs are built before the LLM call from:

- receiver categories: challenges, operations, strategy initiatives, technologies, sustainability, financials
- sender categories: offerings, use cases, value propositions, technologies, proof points, governance

The local Unsloth provider is used only for synthesis. The matcher validates the model output, removes invalid evidence or asset references, drops weak topics, and fills missing topics from deterministic packs so the downstream article step always receives a stable shape.

## Layout JSON Direction

The implemented article generator returns a strict schema similar to:

```json
{
  "template_id": "newsletter_v1",
  "sender_id": "nexaai",
  "receiver_id": "eurologix",
  "topic_id": "topic_01_example",
  "topic_rank": 1,
  "topic_title": "...",
  "article": {
    "headline": "...",
    "subheadline": "...",
    "body_blocks": ["...", "...", "..."],
    "pull_quote": "...",
    "cta": "..."
  },
  "assets": [
    {
      "asset_id": "...",
      "role": "sender",
      "usage": "sender_logo",
      "reason": "...",
      "path": "...",
      "caption": "..."
    }
  ],
  "layout_constraints": {
    "headline_max_words": 12,
    "subheadline_max_words": 24,
    "body_block_count": 3,
    "body_max_words": 350
  },
  "sources": [
    {
      "role": "sender",
      "company_id": "nexaai",
      "evidence_id": "evidence_00001",
      "source_pdf": "nexaai_sender.pdf",
      "page_number": 4,
      "snippet": "..."
    }
  ],
  "warnings": [],
  "schema_name": "b2b_article_v1"
}
```

## Immediate Build Order

1. Implement sender PDF raw parsing with Docling. Done.
2. Store parsed sender evidence as JSON/Markdown artifacts. Done.
3. Add receiver parsing using the same raw parser. Done.
4. Curate sender and receiver evidence into structured company profiles. Done.
5. Build pair-level B2B opportunity mapping from sender and receiver profiles. Done.
6. Add article JSON generation and validation from selected opportunity topics. Done.
7. Add unified PDF-to-article CLI entry point around the pipeline. Done.
8. Add FastAPI endpoints around the pipeline. Next.
9. Add a minimal storage abstraction for parsed profiles, opportunity maps, and generated articles. Next.

## Current Implementation Status

- Raw PDF parsing is implemented for sender and receiver context PDFs using Docling.
- Image extraction and optional VLM caption/classification are implemented.
- Deterministic company context curation is implemented as the bridge between raw parsed evidence and later LLM profile extraction.
- Pair-level B2B opportunity mapping is implemented with deterministic evidence packs, a `mock` provider, and an OpenAI-compatible `unsloth` provider.
- Article JSON generation from selected opportunity topics is implemented with a strict schema, word-limit normalization, source evidence validation, deterministic logo/supporting asset enforcement, contact fallback, a `mock` provider, and an OpenAI-compatible `unsloth` provider.
- A unified `tools.run_b2b_pipeline` entry point is implemented to run parsing, curation, opportunity matching, and article generation into one manifest-backed run folder with parsed image catalogs and a top visual asset catalog.
- CLIs now print clean progress by default and use tqdm for stage, batch, VLM image, article generation, prompt, and artifact-writing loops. Use `--quiet` to suppress progress output.
- Top visual asset catalogs now pin sender and receiver logos first, mark logo fallbacks honestly, and can use Unsloth to rank supporting visuals from asset metadata/source context.
- Local LLM receiver intelligence enrichment is implemented with `mock` and `ollama` providers, but it is supporting context, not the main pipeline path.
- The next core step is exposing the working flow through FastAPI endpoints and persistence.

## Key Risks

- Hallucination if LLM extraction is not grounded in parsed evidence.
- Overly broad extraction schemas that become impossible to validate.
- Treating generated PDF/web dumps as clean truth instead of noisy source material.
- Spending time on final PDF rendering before the API-backed JSON output works.
- Letting a parser library shape the whole app architecture.
- Adding more offline scripts instead of creating the required API boundary.
