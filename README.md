# Jubeex Scrutiny Agent

A LlamaAgents application for classifying and extracting structured data from Indian court petitions (JubeeX filings). It uses **LlamaParse** structured page items (with Markdown fallback), LlamaClassify for petition type, LlamaExtract for a shared **Core Filing Record**, stores results in LlamaCloud Agent Data, and indexes summary + provenance-rich semantic chunks in Pinecone.

# Running the application

This is a LlamaAgents starter. See the [LlamaAgents (llamactl) getting started guide](https://developers.llamaindex.ai/python/llamaagents/llamactl/getting-started/) for local development and deployment.

1. Clone this repo and install [`uv`](https://docs.astral.sh/uv/).
2. Set environment variables (typically in `.env`):
   - `LLAMA_CLOUD_API_KEY` — required for LlamaCloud classify/extract
   - `LLAMA_CLOUD_TIER` — shared Parse/Extract tier (`cost_effective`, `agentic`, or `agentic_plus`); optional `LLAMA_PARSE_TIER`, `LLAMA_SPLIT_PARSE_TIER`, `LLAMA_EXTRACT_TIER`, and `LLAMA_EXTRACT_PARSE_TIER` override individual stages
   - `LLAMA_PARSE_COST_OPTIMIZER` — set `true` to send `processing_options.cost_optimizer.enable` on `agentic` and `agentic_plus` parse jobs. Ignored for `fast` and `cost_effective`
   - `LLAMA_DEPLOY_PROJECT_ID` — optional project scope
   - `LLAMA_CLOUD_BASE_URL` — optional non-production endpoint
   - `LLAMA_DEPLOY_DEPLOYMENT_NAME` — set automatically when deployed
   - `PINECONE_API_KEY`, `PINECONE_INDEX`, `PINECONE_CLOUD`, `PINECONE_REGION` — vector DB
   - `PINECONE_EMBED_MODEL` — integrated embed model (default `llama-text-embed-v2`)
   - `PINECONE_TEXT_FIELD` — record text field mapped for embedding (this index uses `normalized_text`)
   - `PINECONE_NAMESPACE` — namespace for filing vectors (default `jubeex-filings`)
   - `SCRUTINY_RERANK_ENABLED`, `PINECONE_RERANK_MODEL` — defect-aware Pinecone reranking (defaults `true`, `bge-reranker-v2-m3`)
   - `VECTOR_BACKEND` — `pinecone` to index after extract, or anything else to skip
3. Run the **production API** (what your other application should call):

```bash
uv run jubeex-api
# or: uv run uvicorn extraction_review.api:app --host 0.0.0.0 --port 8000
```

OpenAPI: `http://localhost:8000/docs`.

Postman: import `postman/JubeeX-Scrutiny-API.postman_collection.json` and optionally `postman/local.postman_environment.json`. Set `baseUrl` (and `apiKey` if `JUBEEX_API_KEY` is set). Start compiled or split, then **Get job status** — `job_id` and `agent_data_id` are saved automatically.

Run the Llama UI / workflow debugger locally:

```bash
uvx llamactl serve
```

Deploy to [LlamaCloud](https://cloud.llamaindex.ai) via the UI, or with `llamactl`:

```bash
# 1. Push main to GitHub (never commit .env)
# 2. Load local secrets, then apply deployment.yaml
set -a && source .env && set +a
uvx llamactl auth login
uvx llamactl deployments apply -f deployment.yaml
```

`deployment.yaml` maps Pinecone and S3 env vars into LlamaCloud deployment secrets. A local `.env` is not uploaded (it is gitignored), so hosted agents only see secrets listed there or in `[tool.llamadeploy.env]`.

## Compiled splitting: optional local OCR, repair and audit

LlamaCloud Split uses `split.categories` and `split.splitting_strategy` in
`configs/config.json`. Each category description uses IDENTITY, START,
CONTINUE, END, DO NOT SPLIT and REPEAT sections; shared instructions define
nesting, physical-page ownership and Index/folio handling. The configured
`min_pages_per_split: 1` disables size-based merging of short documents, as
documented in the [Split API reference](https://developers.llamaindex.ai/reference/resources/split/methods/create/).
Instructions over 5,000 characters, category names over 200 characters and
descriptions over 2,000 characters fail before submitting an inline split job;
instructions are never silently truncated.

`SPLIT_ENGINE` selects page labeling for `POST /v1/filings/split-petition` and
`POST /v2/filings/split-petition`. Both routes read this one setting:

- `llama` (default): LlamaSplit labels the pages.
- `jev`: Jev labels the pages. `SPLIT_JEV_MODEL` can override the Jev model.

Values are case-insensitive. Any other value fails the split job. Compiled
upload jobs still use LlamaSplit. Restart the API and worker after changing
`SPLIT_ENGINE`.

Production reads `SPLIT_ENGINE` from the `jubeex/prod/scrutiny-agent` Secrets
Manager JSON. Production task rendering uses `--split-engine-from-secret` to
bind that key and remove any plaintext override. After updating the secret,
roll the ECS API, ingestion worker, scrutiny worker, and agent task revisions
so new tasks receive the value; preserve worker autoscaling and image digests.

`SPLIT_RECONCILIATION_MODE` selects compiled-upload and split-petition behavior:

- `llama_only`: compatibility mode. Page parsing and extraction still run.
  One LlamaSplit call returns the page ranges and the canonical document
  types. Deterministic structural page-ownership validation remains mandatory.
  Semantic reconciliation is skipped, so unresolved semantic concerns remain
  flagged for review rather than being treated as validated.
- `targeted`: Local text/layout extraction, OCR and repairs run, but label
  changes are limited to missing/ambiguous pages or supported outer boundaries
  and Index/folio evidence. The workflow reads the source PDF page-by-page
  before that single LlamaSplit call.
- `legacy_full`: Apply the full local repair result, for regression comparison.

A valid mode overrides the compatibility flag `SPLIT_PYTHON_RULES_ENABLED`.
Otherwise that flag selects `targeted` for `true`, `1` or `yes` and `llama_only`
for other values or when unset. Values are case-insensitive. The mode is
captured once per split job. `.env.template` explicitly selects `targeted`.
The worker task definitions and llamadeploy defaults also explicitly select
`targeted`. The split audit artifact records `reconciliation_mode` so the
actual job mode can be checked later. A compiled filing uses one LlamaParse
and one LlamaSplit. That split response supplies the page ranges and the
canonical document types. Local code validates coverage, may narrow a range
at an explicit annexure stamp, and reconciles labels. It does not call Split
a second time for the same file.
`SPLIT_OCR_CONCURRENCY` only tunes local OCR concurrency; it is not another
enable/disable switch.

Registry defect checks use the model selected by the required `model_tier`
request field on index, reindex, and defects-only scrutiny. `low`, `medium`,
and `high` read `SCRUTINY_MODEL_LOW`, `SCRUTINY_MODEL_MEDIUM`, and
`SCRUTINY_MODEL_HIGH`. A missing tier or an empty tier model is rejected
before the job starts. `SCRUTINY_MODEL` remains in config and is not a
fallback for these requests. Vertex and the Gemini Developer API strip a
`google/` prefix; OpenRouter keeps it. Visual-mark detection on the same job
reads that same tier variable, formatted for the vision provider. `VERTEX_MODEL`
and `OPENROUTER_MODEL` stay independent, so a defect-check tier does not change
extraction.
For ECS queue, lease, callback, and rollout checks see
[`docs/ecs-worker-operations.md`](docs/ecs-worker-operations.md). Gemini 4
Argon must be validated for project access, latency, 429 rate, cost, and defect
accuracy before a production rollout.
Checked-in release defaults use the enabled production defects from the DB
catalogue (`SCRUTINY_CATALOGUE_SOURCE=db`, `SCRUTINY_DEFECTS=all`). The former
11-code JSON subset is only an explicit test override. SQS workers impose a
configurable 90-minute workflow deadline by default so a hung job fails with
a terminal callback rather than remaining in Review indefinitely. This does
not replace live queue, Vertex-capacity, and backend acceptance testing.

`SPLIT_OUTPUT_DOCUMENTS` controls which sliced PDFs are emitted, without
changing extraction, classification, reconciliation, or page-level auditing.
Unset or blank defaults to `Annexures, Cover Page`; explicit `All` preserves every detected output. `Annexures` selects all
numbered and generic annexure outputs. A comma-, semicolon-, or pipe-separated
list selects matching canonical document names, for example
`Annexure P-9, Main Petition`. Non-selected source pages remain in the immutable
compiled PDF and page manifest with `excluded_by_split_output_filter`; they
are not silently reassigned or copied into another document. The audit records
the configured filter and selected/excluded slots. The repository deployment
defaults in `.env.template`, the LlamaDeploy project settings, and the ECS task
templates explicitly select `All`. An unset runtime variable still falls back
to `Annexures, Cover Page`. Deploy updated agent and worker task definitions for
this repository setting to take effect in a live environment.

In either mode, Python downloads the source PDF, maps document categories to
configured upload slots, copies pages and uploads the resulting PDFs. Pages
without an assigned slot are retained as Unidentified when `All` is selected;
with a restrictive output filter, that slot is emitted only if it is selected.

In every mode, separate generic `Annexures` and `Application` segments remain
separate files when their pages retain those generic labels. The slicer uses
remote boundaries only within the final assignments: reclassified pages and
numbered local document identities are not overwritten. Newly assigned generic
pages outside matching remote segments are retained in separate contiguous runs.
Generic annexures use `Annexure 1`, `Annexure 2`, etc. (`annexure_1`, `annexure_2`
upload IDs): these are segment ordinals, not inferred printed P/A/R numbers.
Explicit numbered categories returned by LlamaCloud are preserved. Existing
catalog grouping (for example Synopsis + LOD and Vakalatnama + Memo of Appearance)
is retained for frontend compatibility; it does not reclassify page content.

Local boundary checks distinguish outer annexure stamps from wrapped narrative
references and case-specific exhibit-list appendices inside a common judgment.
They are stateful rather than page-by-page: once a page independently opens a
document, later pages keep that document owner until another page provides a
verified document-start heading. A Llama category change based only on body
text cannot cut a continuation page out of an annexure, application, petition,
judgment, Synopsis, LOD or other multi-page filing document. Master-Index and
folio evidence can still replace the resulting range when it provides stronger
filing-level boundaries. ``True Copy`` is supporting evidence only, not a
mandatory end marker, because it is optional, OCR-sensitive and can appear
inside reproduced records.
They also retain an application's numbered body, prayer and filing signature
before the actual exhibit it introduces. These complement the positive
`START`/`CONTINUE`/`END` criteria and negative `DO NOT SPLIT` rules in the config;
adding an unused JSON rule field alone does not affect the splitter.
Reproduced e-filing packets retain their internal Index and affidavit when
matching docket/source headers establish continuity. A completed judgment
followed by a different court packet without a verified outer boundary receives
an advisory `unresolved_source_transition` flag, not a guessed annexure number.
Blank Index cells remain unknown when more than one document occupies the gap;
an entire gap is never assigned to its first unresolved annexure. A consistent
sequence of explicit exhibit stamps can reject a stale, contradictory Index
range. Geometry-recovered narrative range citations may resolve an unstamped
indexed court packet only with a matching source case, consistent folio offsets
at both ends, and no conflicting outer document. A citation does not move its
own page out of the citing application or chronology.
Court neutral citations are not chronology year entries; a judgment's initial
party-caption pages remain with its later judgment title when source identity
and pagination corroborate that continuation.
Sparse scanned text (for example just a case number) still requires OCR;
inherited court page numbers are not assumed
to be physical PDF positions. A missing source range cannot be reconstructed
from incorrectly sliced outputs alone: rerun the original combined paper book.

Extraction, separate-file verification and scrutiny checks are unchanged.
Deploy the updated ingestion worker image, set the mode on that worker's
environment (for ECS, its task definition), and restart/roll out the worker.
Editing your laptop's `.env` does not change a deployed ECS worker. Start a
fresh split; existing split artifacts are not rewritten. Look for
`[SplitMode] mode=llama_only`, `mode=targeted` or `mode=legacy_full` and the matching
`[SplitTiming]` entries in worker logs. Enabled mode requires Tesseract and its
language data, which are included in the repository's worker Dockerfiles.

## Features

- **Parse**: LlamaParse produces per-page markdown used for Pinecone page chunks
- **Petition classification**: LlamaClassify labels filings as one of:
  - `SLP_CIVIL`
  - `SLP_CRIMINAL`
  - `TRANSFER_PETITION_CIVIL`
  - `TRANSFER_PETITION_CRIMINAL`
  - `ARBITRATION_PETITION`
  - `WRIT_PETITION_CIVIL`
  - `WRIT_PETITION_CRIMINAL`
  - `other`
- **Core Filing Record extraction**: One schema for all types (`CoreFilingRecord`), including:
  - Court, petition type, special category
  - Cause title (raw + formatted petitioner vs respondent)
  - Petitioners and respondents (identity, address, relations)
  - Matter classification (category / subcategory / PIL)
  - Impugned order details
  - Advocate on Record (AOR) contact and registration
  - Filing summary (documents, annexures, applications, review estimate)
- **Parallel classify + extract**: After parse, extraction starts and classification runs alongside
- **Agent Data storage**: Results land in collection `jubeex-filing-extraction`, deduplicated by file hash
- **Pinecone vector index**: Upserts (1) a filing summary vector and (2) per-page chunks from Parse. Embeddings are **not** generated in-app — Pinecone’s integrated model (`llama-text-embed-v2`) embeds server-side
- **Review UI**: Upload filings, watch workflow progress, edit/approve extracted records
- **Defect check**: `POST /v1/filings/{id}/scrutiny` (or UI `scrutiny-check`) runs after extract. Agent Data is usually `pending_review`; approval is not required. Report is stored on the same Agent Data item.

How the live path is wired (diagrams for non-developers): [docs/how-it-works.md](docs/how-it-works.md). Agent orientation for code changes: [AGENTS.md](AGENTS.md).

## Project layout

```
configs/config.json          # Classify rules + extract-jubeex schema
src/extraction_review/
  process_file.py            # Main process-file workflow
  metadata_workflow.py       # Schema metadata for the UI
  config.py                  # Pydantic models and filing types
  clients.py                 # LlamaCloud client / env wiring
  vector_store.py            # Pinecone upsert/search (integrated embeddings)
  json_util.py               # Schema helpers
ui/                          # Vite + React review app
tests/                       # Workflow tests
pyproject.toml               # Package + llamadeploy workflow/UI config
```

## Configuration

- Runtime settings: `configs/config.json`
  - `parse` — LlamaParse tier/version
  - `classify` — rules, FAST mode, first 5 pages for classification
  - `extract-jubeex` — Core Filing Record JSON schema, agentic tier, source citations + confidence scores
  - `split` — LlamaSplit categories; required when indexing Pinecone (`document_part` labels). A Split failure stops `process-file`.
- Python models and collection name: `src/extraction_review/config.py`
- Workflow registration: `[tool.llamadeploy]` in `pyproject.toml`

## How it works

1. **Upload / ingest**: UI uploads a PDF to LlamaCloud, **or** your backend starts `process-file` with `file_url` (S3/HTTPS). The workflow downloads the PDF, uploads it to LlamaCloud, then classifies and splits.
2. **Parse**: LlamaParse converts the PDF to per-page markdown.
3. **Start extraction**: Starts a LlamaExtract job with the JubeeX schema.
4. **Classify (parallel)**: LlamaClassify picks petition type; on failure defaults to `other`.
5. **Complete extraction**: Waits for extract, validates against `CoreFilingRecord`, stamps classification + parse metadata.
6. **Split** (when Pinecone is on): LlamaSplit labels each page. Empty or failed Split stops the workflow before Agent Data is saved.
7. **Store**: Dedupes by `file_hash`, then creates Agent Data in `jubeex-filing-extraction`.
8. **Vector index**: Upserts a summary vector plus page chunks with `document_part`. Pinecone embeds with the integrated model.
9. **Review**: UI lists items for review/edit.

Vector helpers: `src/extraction_review/vector_store.py` (`upsert_records`, `build_page_records`, `gather_filing_evidence_pool`).

### Validate Pinecone workspace data

Run the read-only validator with a workspace UUID. It loads Pinecone settings
from `.env`, scans the configured namespace, and checks tenant isolation,
required metadata, text content, record IDs, schema versions, generations, and
duplicate logical chunks. The command never creates, updates, or deletes data.

```bash
uv run jubeex-validate-pinecone WORKSPACE_UUID
uv run jubeex-validate-pinecone WORKSPACE_UUID --json
```

The command exits `0` when no validation errors are found, `1` when data fails
validation, and `2` when the validation operation itself cannot run.

### Workflows

| Workflow | Module | Role |
| --- | --- | --- |
| `process-file` | `src/extraction_review/process_file.py` | Backend entry: `job_type=upload_compiled` classifies/slices a compiled PDF then runs extract; `job_type=upload_separate` runs extract on labeled files |
| `process-split-files` | `src/extraction_review/process_split_files.py` | extract / overlay / Agent Data / Pinecone (UI submit, or nested from `process-file`) |
| `metadata` | `src/extraction_review/metadata_workflow.py` | Expose JSON schema, per-type schemas, and collection name to the UI |
| `scrutiny-check` | `src/extraction_review/scrutiny_workflow.py` | Extracted filings (`pending_review` or `approved`): Pinecone excerpts, OpenRouter per defect, save on same Agent Data item |

### Production API (other applications)

Your backend should call this FastAPI, not LlamaDeploy `/workflows/.../run-nowait`. Set `JUBEEX_API_KEY` in production and send it as `Authorization: Bearer …` or `X-API-Key`.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/v1/health` | Liveness (no auth) |
| `GET` | `/v1/catalog` | Filing types and document slots |
| `POST` | `/v1/filings` | Start compiled or separate-file processing |
| `GET` | `/v1/jobs/{job_id}` | Poll until `completed` or `failed` |
| `PATCH` | `/v1/filings/{agent_data_id}` | Set review status (`approved` / `rejected` / `pending_review`) |
| `POST` | `/v1/filings/{agent_data_id}/scrutiny` | Start defect check |
| `GET` | `/v1/jobs/{job_id}` | Poll scrutiny (same jobs resource) |

**1. Start a filing** — body is the payload itself (no `start_event` wrapper):

```json
POST /v1/filings
{
  "job_type": "upload_separate",
  "filing_type": "SLP_CIVIL",
  "organization_id": "3f2a9c1e-8b44-4d21-9a70-1c8d4e6b2f11",
  "workspace_id": "b20c7d91-4e55-48aa-a013-9d6e2f88c104",
  "user_id": "7b12e4aa-0d55-4c91-b3e8-2a6f19c8d447",
  "documents": [
    {
      "name": "01_Petition.pdf",
      "document_id": "11aa22bb-33cc-44dd-85ee-66ff77889900",
      "download_url": "https://storage.example/01_Petition.pdf"
    }
  ]
}
```

`202` response:

```json
{ "job_id": "…", "status": "accepted", "poll_url": "/v1/jobs/…" }
```

Use `job_type: "upload_compiled"` with one compiled PDF in `documents` for the full-petition path (classify, slice, then extract). Send `filing_type` (`SLP_CIVIL`, `SLP_CRIMINAL`, `TRANSFER_PETITION_CIVIL`, or `TRANSFER_PETITION_CRIMINAL`) when you know the type so slicing still runs if classify returns `other`.

**2. Poll** `GET /v1/jobs/{job_id}` until `status` is `completed`. Then read `agent_data_id` (`agd-…`). `organization_id`, `workspace_id`, `user_id`, and `documents` are on `result`. Extracted JSON is on the webhook / S3 artifacts — there is no `GET /v1/filings/{id}`.

**3. Approve (optional)** `PATCH /v1/filings/{agent_data_id}` — no Llama UI:

```json
{ "status": "approved" }
```

**4. Run scrutiny** `POST /v1/filings/{agent_data_id}/scrutiny` with an optional body:

```json
{
  "file_hash": "8adf76ba0ba44d4561ab5a4ad88e3d6e97e56a32010ac8c08f39b5f8c1d01340",
  "file_url": "https://storage.example/filings/Defect_SLP_Civil.pdf"
}
```

Send both, either, or `{}`. `download_url` is accepted as an alias of `file_url`. Then poll `GET /v1/jobs/{job_id}` again. The report is `result.report`.

Job state is in-memory on this process. Poll until complete; do not assume jobs survive a restart.

### Backend integration (LlamaDeploy UI / debugger)

The Llama UI still uses `POST .../workflows/process-file/run-nowait` with a `start_event` wrapper. Applications should use `/v1` above instead. Do not send `"handler_id": "string"`.

## Linting and type checking

Python:

```bash
uv run hatch run lint
uv run hatch run typecheck
uv run hatch run test
# run all at once
uv run hatch run all-fix
```

JavaScript (from `ui/`):

```bash
pnpm run lint
pnpm run format
pnpm run build
# run all at once
pnpm run all-fix
```

## Platform credits

The agent supports configurable per-page credits, organization-scoped user/team
wallets, and PostgreSQL usage/ledger records. Scrutiny Hub provides an admin
Credits page for rates, funding, and usage. See [credit metering setup and API](docs/credit-metering.md)
before setting `CREDITS_ENABLED=true` on the API and workers.
