# Windshear

An agentic scientific literature extraction pipeline exposed as two MCP servers.

It searches PubMed (or accepts uploaded PDFs), runs a LangGraph-powered extraction agent on each paper, and optionally aligns the extracted mutation positions onto a global reference coordinate system using MAFFT.

---

## Overview

**Two independent MCP servers:**

| Server | Module | Purpose |
|---|---|---|
| `windshear-extraction` | `mcp_extraction` | Searches PubMed / processes PDFs → runs the agentic extraction loop → returns structured records |
| `windshear-alignment` | `mcp_seq_alignment` | Takes extracted mutation records → resolves background sequences → aligns to global FASTA references → returns global-coordinate positions |

The two servers are fully decoupled. The extraction server can be used standalone; the alignment server takes its input as a list of records (from `get_run`) or a TSV file path.

---

## Prerequisites

- Python 3.11+ (a `.venv` is expected at the project root)
- **MAFFT** — required for the alignment server
  - On Windows: install via WSL (`sudo apt install mafft`) or download the Windows binary
  - Default command: `wsl mafft` (see `.env`)
- An OpenAI-compatible LLM endpoint (required for extraction)
- NCBI E-utilities access (optional API key speeds up PubMed lookups)

---

## Setup

### 1. Clone / navigate to the project

```
cd C:\Users\dineshd\Documents\2026\AI-Pipeline\windshear
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure environment

```powershell
Copy-Item .env.example .env
```

Edit `.env` and fill in the required values:

```env
# Required for extraction
LLM_URL=http://localhost:8000/v1/chat/completions
LLM_MODEL=your-model-name
LLM_API_KEY=your-api-key-if-needed

# Required for PubMed + alignment
NCBI_EMAIL=your@email.com
NCBI_API_KEY=your-ncbi-api-key   # optional but raises rate limit from 3 to 10 req/s

# Optional: for open-access PDF fallback
UNPAYWALL_EMAIL=your@email.com
```

See `.env.example` for the full list of settings with defaults and explanations.

---

## Running the servers

### Extraction server

```powershell
.\.venv\Scripts\python.exe -m mcp_extraction
```

### Alignment server

```powershell
.\.venv\Scripts\python.exe -m mcp_seq_alignment
```

Both servers communicate over stdio (MCP stdio transport).

---

## Connecting via VS Code

The `.vscode/mcp.json` is already configured:

```json
{
  "servers": {
    "extraction-mode": {
      "type": "stdio",
      "command": "${workspaceFolder}/.venv/Scripts/python.exe",
      "args": ["-m", "mcp_extraction"],
      "env": { "PYTHONPATH": "${workspaceFolder}" }
    },
    "alignment-mode": {
      "type": "stdio",
      "command": "${workspaceFolder}/.venv/Scripts/python.exe",
      "args": ["-m", "mcp_seq_alignment"],
      "env": { "PYTHONPATH": "${workspaceFolder}" }
    }
  }
}
```

---

## Extraction server — MCP tools

### `run_extraction_query`
Start a PubMed-search extraction run.

```json
{
  "query": "influenza HA mutations antigenic drift",
  "context": {
    "goal": "Collect amino-acid substitutions in influenza HA affecting antigenic properties",
    "fields": [
      {"name": "Mutation", "description": "AA substitution e.g. E327G"},
      {"name": "Protein", "description": "Viral protein e.g. HA"},
      {"name": "Effect", "description": "Reported effect e.g. antigenic drift"}
    ],
    "multi_record": true
  },
  "dataset_name": "ha_mutations",   // optional, must be pre-created
  "max_papers": 5                   // optional override
}
```

Returns `{run_id, status: "pending"}` immediately.

### `run_extraction_pdf`
Start a PDF extraction run. `pdf_base64` is a base64-encoded PDF.

### `get_run`
Poll until `status` is `completed`, `partial`, `failed`, or `cancelled`.

```json
{"run_id": "abc123def456"}
```

Returns `{run_id, status, total_records, total_papers, records: [...]}`.

Each record contains: `external_id`, `title`, `year`, `doi`, `record_id`, `quarantine_reason`, `reviewer_verdict`, `reviewer_note`, plus the extracted fields.

### `get_run_events`
Incremental progress events. Use `since` to poll new events only.

### `get_run_tsv`
Results as a TSV string (header + data rows).

### `cancel_run`
Cooperative cancel of an in-progress run.

### `create_dataset` / `list_datasets` / `get_dataset_records`
Manage persistent named datasets that runs can append to.

Dataset TSV columns: extracted field names (sanitized) + `external_id`, `title`, `year`, `doi`, `record_index`, `extracted_at`, `reviewer_verdict`, `reviewer_note`.
Only accepted (non-quarantined) records are written; reviewer verdict and note are included so downstream consumers can filter or audit flagged records.

---

## Alignment server — MCP tools

### `run_alignment`
Map extracted mutation positions to global reference coordinates.

```json
{
  "alignment_template": {
    "mapping": {
      "mutation": "Mutation",
      "protein": "Protein",
      "subtype": "Subtype",
      "neutral_strain": "Strain"
    },
    "references": {
      "global_fasta": ">H1N1_HA\nMKAILV...",
      "subtype_fasta": ">H3N2_HA\nMKTII..."
    },
    "output_fields": ["global_position", "global_mutation_1letter", "confidence", "warnings"]
  },
  "records": [...],       // from get_run or get_dataset_records
  "tsv_path": null,       // OR a path to a TSV file
  "job_name": "my_run_001"
}
```

Returns `{status, mapped, total, counts, results, merged_records, output_files}`.

### `validate_alignment_template`
Validate a template against a list of field names before running.

### `list_alignment_outputs`
List alignment output files previously written.

---

## Typical workflow

```
1. create_dataset (name="ha_mutations", fields=[...])
2. run_extraction_query (query="...", dataset_name="ha_mutations")
3. Poll get_run_events until done
4. get_run_tsv → save TSV
5. run_alignment (template, tsv_path=<saved tsv>)
6. get_dataset_records (name="ha_mutations") → review accumulated data
```

---

## Running tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

Test files:
- `tests/test_units.py` — unit tests for alignment mapper, parsing, numbering
- `tests/test_mcp_extraction.py` — extraction MCP tool integration tests
- `tests/test_mcp_alignment.py` — alignment MCP tool integration tests
- `tests/test_persistence_clean_records.py` — persistence layer tests
- `tests/test_extraction_no_alignment.py` — extraction without alignment

---

## Output files

```
output/                            # extracted dataset TSVs (flat)
├── <name>.tsv                     # accumulated dataset records (fields + reviewer_verdict/note + metadata)
├── <name>.meta.json               # dataset schema + metadata
└── <run_id>.tsv                   # per-run clean-records export

output_log/                        # extraction run archives
└── <run_id>.zip                   # run.json, papers.tsv, events.jsonl, agent_steps.jsonl

output_alignments/                 # sequence alignment results
├── mapping_<job>_<timestamp>.json # alignment results (full detail)
└── mapping_<job>_<timestamp>.csv  # alignment results (flat CSV)

logs/
├── extraction/                    # extraction server logs
├── agent/                         # per-run agent step logs
└── sequence_alignment/
    └── alignment.log              # cumulative alignment log
```

`output/` and `output_log/` are swept after `EVENT_RETENTION_DAYS` (default 30).
Alignment outputs in `output_alignments/` are never combined with extraction
outputs.

---

## Configuration reference

| Variable | Default | Purpose |
|---|---|---|
| `LLM_URL` | `http://localhost:8000/v1/chat/completions` | OpenAI-compatible endpoint |
| `LLM_MODEL` | (required) | Model name |
| `LLM_API_KEY` | `""` | Bearer token |
| `LLM_REASONING_EFFORT` | `low` | Sent as `reasoning_effort`; empty to omit |
| `LLM_TIMEOUT` | `300` | Seconds |
| `HTTP_TIMEOUT` | `20` | Outbound HTTP timeout |
| `NCBI_MAX_RPS` | `3` | PubMed rate limit (10 with API key) |
| `FETCH_CONCURRENCY` | `3` | Parallel paper fetches |
| `PAPER_CONCURRENCY` | `3` | Parallel paper extraction |
| `SEARCH_RESULTS_PER_ROUND` | `10` | Papers extracted per query |
| `SEARCH_POOL_MULTIPLIER` | `5` | PubMed pool = N × multiplier before ranking |
| `AGENT_MAX_STEPS_PER_PAPER` | `20` | Per-paper step budget |
| `AGENT_MAX_CRITIQUE_ROUNDS` | `2` | Critique rounds per paper |
| `AGENT_MAX_REVIEW_REPAIR_COUNT` | `2` | Review+repair passes per paper |
| `GLOSSARY_ENABLED` | `true` | Auto-expand abbreviations |
| `EXTRACTION_TEXT_LIMIT` | `35000` | Max chars per LLM call |
| `EXTRACTION_CHUNK_SIZE` | `15000` | Rolling chunk size |
| `EXTRACTION_CHUNK_OVERLAP` | `1500` | Chunk overlap |
| `UPLOAD_MAX_BYTES` | `10000000` | Max PDF upload size |
| `EVENT_RETENTION_DAYS` | `30` | Days to keep old run archives |
| `MAFFT_COMMAND` | `wsl mafft` | MAFFT invocation |
| `MAPPER_MIN_IDENTITY` | `0.80` | Alignment identity threshold |
| `MAPPER_MIN_COVERAGE` | `0.85` | Alignment coverage threshold |
| `MAPPER_REQUIRE_IDENTITY` | `false` | Reject cross-subtype alignments |
| `NCBI_EMAIL` | (required for NCBI) | Entrez email |
| `NCBI_API_KEY` | `""` | NCBI API key |
