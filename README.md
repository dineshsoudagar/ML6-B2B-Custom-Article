# B2B Custom Article Generator

This project is a local prototype for generating grounded, layout-ready B2B marketing articles from two company context PDFs:

- a sender PDF describing the company that wants to sell or communicate
- a receiver PDF describing the target company
- an optional human article brief

The output is structured article JSON plus a Markdown preview and source/asset metadata. The system is designed to constrain LLM generation with parsed evidence rather than asking a model to freely summarize large documents.

## Architecture

```text
FastAPI Web UI or CLI
  -> PDF upload / input selection
  -> Docling PDF parsing
  -> optional VLM image captioning and asset classification
  -> deterministic sender and receiver profile curation
  -> visual asset catalog
  -> opportunity matching, unless a human prompt is supplied
  -> article generation
  -> schema validation, source cleanup, and file output
```

Important modules:

- `app/api/` exposes the local FastAPI UI and artifact endpoints.
- `app/services/docling_pdf_parser.py` parses PDFs into text, tables, images, and source metadata.
- `app/services/company_context_curator.py` turns raw parsed evidence into role-specific company profiles.
- `app/services/b2b_opportunity_matcher.py` builds sender/receiver opportunity topics.
- `app/services/b2b_article_generator.py` creates validated article JSON and Markdown.
- `app/services/b2b_pipeline_runner.py` orchestrates the end-to-end run.
- `tools/` contains CLI entry points for the API and individual pipeline stages.

## Installation

Use Python 3.11-3.13.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

For local LLM generation, install `llama.cpp` so `llama-server` is available on `PATH`. The launcher can install it through `winget` when run with `-InstallLlamaCpp`.

## Launch The Local UI

Fastest UI smoke test, no model server:

```powershell
.\launch-local.ps1 -MockOnly
```

Local model-backed run:

```powershell
.\launch-local.ps1 -InstallLlamaCpp -ModelPreset 12gb
```

Then open:

```text
http://127.0.0.1:8000/
```

The launcher creates or reuses `.venv`, installs dependencies, starts the FastAPI UI, and, unless `-MockOnly` or `-SkipModelServer` is used, starts a local OpenAI-compatible model endpoint at:

```text
http://127.0.0.1:8888/v1
```

The launcher pins the VLM stack to CUDA 12.8 PyTorch wheels:

```powershell
python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
```

You can also start only the API/UI:

```powershell
python -m tools.run_api --host 127.0.0.1 --port 8000
```

## Model Presets

The `unsloth` provider name in this code means "call a local OpenAI-compatible endpoint." It does not require Unsloth Studio. The launcher uses `llama-server -hf ...` for model serving.

There is intentionally no default model preset. Pick one explicitly so the launcher does not accidentally download a large model.

| Preset | Model | Variant | Notes |
| --- | --- | --- | --- |
| `24gb` | `unsloth/Qwen3.6-35B-A3B-MTP-GGUF` | `UD-Q4_K_M` | Highest local quality target, largest download/runtime footprint. |
| `16gb` | `unsloth/Qwen3.5-9B-GGUF` | `Q8_0` | Stronger 9B option if memory allows. |
| `12gb` | `unsloth/Qwen3.5-9B-GGUF` | `UD-Q4_K_XL` | Recommended balanced local preset. |
| `6gb` | `unsloth/Qwen3.5-4B-GGUF` | `UD-Q4_K_XL` | Smaller and faster, weaker on long JSON tasks. |
| `custom` | supplied by `-Model` | supplied by `-ModelVariant` | Use an explicit Hugging Face GGUF repo and variant. |

For deterministic tests and UI checks, use `mock` providers in the UI or `-MockOnly` in the launcher.

## Run The Pipeline From CLI

The repository keeps one demo input pair under `data/pairs/sap-dhl/`.

Prompt-guided article:

```powershell
python -m tools.run_b2b_pipeline `
  --sender-pdf data\pairs\sap-dhl\01_sap_business_ai_jx_202403.pdf `
  --receiver-pdf data\pairs\sap-dhl\DHL-Group-2024-Annual-Report.pdf `
  --sender-id sap `
  --receiver-id dhl `
  --article-prompt "Write a concise article for DHL about using SAP Business AI to reduce manual logistics workload." `
  --article-provider mock `
  --no-vlm
```

Automatic opportunity matching and article generation:

```powershell
python -m tools.run_b2b_pipeline `
  --sender-pdf data\pairs\sap-dhl\01_sap_business_ai_jx_202403.pdf `
  --receiver-pdf data\pairs\sap-dhl\DHL-Group-2024-Annual-Report.pdf `
  --sender-id sap `
  --receiver-id dhl `
  --opportunity-provider mock `
  --article-provider mock `
  --top-n 3 `
  --no-vlm
```

Switch the providers to `unsloth` when the local model endpoint is running.

## Outputs

Generated files are written under ignored `data/` subdirectories:

```text
data/uploads/<sender>-<receiver>/<run-id>/   uploaded PDFs from the Web UI
data/runs/<sender>-<receiver>/<run-id>/      end-to-end run artifacts
data/logs/                                   local launcher/model logs
data/parsed/                                 parser CLI outputs
data/curated/                                curator CLI outputs
data/matched/                                opportunity matcher CLI outputs
data/articles/                               article generator CLI outputs
data/generated/                              optional web-to-PDF utility outputs
```

A normal run folder contains:

```text
manifest.json
parsed/
curated/
images/top_assets.json
matched/
articles/article_index.json
articles/*_article.json
articles/*_article.md
```

The API serves generated run artifacts read-only under `/artifacts/runs/...`.

## Tests

Run syntax checks:

```powershell
python -m compileall app tools tests
```

Run the test suite:

```powershell
python -m unittest discover -s tests
```

The tests use mock providers and temporary directories; they do not require a local LLM.

## Known Limitations

- This is a local prototype, not a production deployment.
- There is no authentication, queueing, persistent database, or cloud object store.
- Docling, Transformers, and VLM dependencies can be heavy on a fresh machine.
- Local model quality depends on the selected GGUF model and available memory.
- The mock provider validates the pipeline shape but does not produce final-quality marketing copy.
- The output is grounded by source IDs and validation, but generated prose still needs human review before external use.
