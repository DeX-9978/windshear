# Build Spec: Agentic Literature Extraction Service (standalone, MCP-ready)

**Build location:** a NEW isolated directory (e.g. `C:\Users\dineshd\Documents\2026\AI-Pipeline\windshear`). Nothing in stormcutter is modified. This document is self-contained: every model, prompt, algorithm, schema, and API contract needed to build the service is specified here.

---

## 1. Goals & non-goals

**Goal:** a backend-only service exposing ONE agentic extraction pipeline that an external agent (chatbot / future MCP client) drives. Two input paths, one extraction engine, JSON output, optional pre-registered dataset persistence.

**In scope (Phase 1):**
- Input Option 1 — PDF upload (full-text articles), parsed with PyMuPDF
- Input Option 2 — query → PubMed-only search → one LLM relevance-ranking call → top N relevant articles (N = fixed config)
- Inline extraction context per run: agent goal + fields (name, description) + multi_record flag. No saved templates.
- Fixed default prompts for extraction / critique / targeted fix / normalization / decide loop / reviewer. Users inject only the extraction context.
- Virology domain knowledge auto-injected into prompts when detected (extensible pack system).
- Proven LangGraph decide-loop engine with step budgets, loop protection, accept gate, terminal reviewer.
- JSON output with per-paper best-effort records + status (`accepted` / `rejected` / `force_stopped` / `failed`).
- Pre-registered datasets: separate API creates a named SQLite table; a run opts in via `dataset_name`.
- Event stream + LLM usage counters so the driving agent can monitor progress.
- Minimal test page (PDF upload + query form + JSON viewer) — testing only, the chatbot is the real frontend.

**Non-goals (Phase 1):** MCP protocol wrapping (Phase 2), authentication, multi-source search, templates, Template Studio, curation lifecycle, Basic/Assisted modes, CSV/table output formats.

---

## 2. Architecture

```mermaid
flowchart TB
    subgraph Inputs
        PDF["POST /api/runs/pdf<br/>(multipart PDFs)"]
        Q["POST /api/runs<br/>(query JSON)"]
    end
    subgraph Run orchestration
        ORCH["orchestrator.execute_run<br/>(async task, in-memory registry)"]
        REF["Query reformulation (fixed)"]
        SEARCH["PubMed esearch+efetch<br/>(NCBI limiter 3 req/s)"]
        RANK["LLM relevance ranking<br/>(one call, title+abstract)"]
        FETCH["Full-text fetcher<br/>(NCBI efetch → Europe PMC → Unpaywall → PDF)"]
    end
    subgraph Per-paper agent loop (LangGraph)
        DECIDE["decide (LLM)"] --> TE["tool_execute: extract"] & TC["tool_execute: critique"] & TL["tool_execute: lookup"] & RR["review_repair"] & FIN["finalize"]
        TE & TC & TL --> DECIDE
        RR --> DECIDE
        FIN --> OUT
    end
    subgraph Support
        DOM["domain.py<br/>auto-detect + inject"]
        PROMPTS["agent/prompts.py<br/>fixed defaults"]
        AT["agent/agent_tools.py<br/>extract/critique/repair/review/lookup"]
        QC["quote checks + auto-checks<br/>(dedupe, quarantine)"]
    end
    PDF --> ORCH
    Q --> REF --> SEARCH --> RANK --> FETCH --> ORCH
    ORCH --> DECIDE
    DOM --> PROMPTS
    PROMPTS --> TE & TC & DECIDE
    AT --> TE & TC & TL & RR
    QC --> FIN
    FIN --> OUT["RunResult JSON<br/>per-paper status + records"]
    OUT --> DS["dataset_store<br/>(optional, pre-registered)"]
    ORCH --> EV["events (in-memory + SQLite)"]
    EV --> API["GET /api/runs/{id}, /events"]
```

---

## 3. Directory layout & dependencies

```
windshear/
├── requirements.txt
├── .env.example
├── app/
│   ├── main.py                  # FastAPI app, startup, routers, test-page mount
│   ├── config.py                # .env loading + all settings
│   ├── models.py                # Pydantic request/response/domain models
│   ├── db.py                    # SQLite schema init + retention sweep
│   ├── pdf_text.py              # PyMuPDF extraction + upload validation
│   ├── llm/
│   │   ├── client.py            # OpenAI-compatible chat client + usage counters
│   │   ├── parsers.py           # robust JSON/JSONL parsing (think-block, fences, repair)
│   │   └── chunking.py          # rolling chunker with overlap
│   ├── sources/
│   │   └── pubmed.py            # esearch + efetch (E-utilities)
│   ├── fetcher.py               # full-text acquisition chain + PDF parsing reuse
|   ├── domain/
│   │   ├── domains.py           # YAML pack loading + trigger detection
│   │   └── packs/virology.yaml
│   ├── agent/
│   │   ├── prompts.py           # ALL fixed default prompts
│   │   ├── agent_tools.py       # extract/critique/repair/review/lookup call wrappers + parsers
│   │   ├── extraction_agent.py  # LangGraph state machine (decide → tool_execute → finalize)
│   │   └── ranker.py            # LLM relevance ranking over PubMed results
│   ├── pipeline/
│   │   ├── state.py             # RunState (record + emitter + cancel)
│   │   ├── events.py            # EventEmitter (in-memory ring + SQLite)
│   │   ├── registry.py          # in-memory run registry + asyncio tasks
│   │   ├── persistence.py       # runs/papers/events/llm_calls/agent_steps writers
│   │   ├── dataset_store.py     # pre-registered dataset tables
│   │   └── orchestrator.py      # top-level orchestration per run
│   ├── api/
│   │   ├── runs.py              # run endpoints
│   │   ├── datasets.py          # dataset endpoints
│   │   └── health.py
│   └── testpage/
│       ├── index.html           # minimal test UI
│       └── app.js
```

**requirements.txt**
```
fastapi
uvicorn[standard]
httpx
pymupdf
pydantic
PyYAML
langgraph
python-multipart
```

---

## 4. Configuration (`.env`)

| Key | Default | Purpose |
|---|---|---|
| `LLM_URL` | `http://localhost:8000/v1/chat/completions` | OpenAI-compatible chat-completions endpoint |
| `LLM_MODEL` | (required) | model name sent in payload |
| `LLM_API_KEY` | `""` | if non-empty, sent as `Authorization: Bearer <key>` |
| `LLM_REASONING_EFFORT` | `"low"` | sent as `reasoning_effort`; `""` omits the param |
| `LLM_TIMEOUT` | `300` | seconds |
| `HTTP_TIMEOUT` | `20` | outbound HTTP (PubMed/fetcher) |
| `NCBI_MAX_RPS` | `3` | E-utilities rate limit |
| `FETCH_CONCURRENCY` | `3` | sequential per-paper loop; parallel fetches only |
| `SEARCH_RESULTS_PER_ROUND` | `10` | **N** — relevant articles selected per query round (fixed) |
| `SEARCH_POOL_MULTIPLIER` | `5` | PubMed pool size = N × multiplier before ranking |
| `AGENT_MAX_STEPS_PER_PAPER` | `15` | hard per-paper step budget |
| `EXTRACTION_TEXT_LIMIT` | `35000` | max chars of text per LLM call |
| `EXTRACTION_CHUNK_SIZE` | `15000` | rolling chunk size |
| `EXTRACTION_CHUNK_OVERLAP` | `1500` | overlap between chunks |
| `THINKING_MAX_TOKENS_BONUS` | `12000` | extra max_tokens headroom |
| `UPLOAD_MAX_BYTES` | `52428800` | 50 MB per uploaded PDF |
| `DB_PATH` | `./extraction.db` | SQLite main database |
| `LOG_DIR` | `./logs` | run logs, `agent/{run_id}.log` |
| `EVENT_RETENTION_DAYS` | `30` | retention sweep |

---

## 5. Data models (`models.py`)

```python
class ExtractionField(BaseModel):
    name: str                      # column/JSON key, e.g. "Mutation"
    description: str               # what to capture, injected verbatim into prompts

class ExtractionContext(BaseModel):
    goal: str                      # agent's end goal for the extraction
    fields: list[ExtractionField]  # >= 1
    multi_record: bool = True      # one record per instance (e.g. mutation) vs one per paper

class RunStatus(str, Enum):
    PENDING, RANKING, FETCHING, EXTRACTING, COMPLETED, PARTIAL, FAILED, CANCELLED
    # PARTIAL = finished, but some papers failed fetch/extraction (see total_failed)

class PaperStatus(str, Enum):
    ACCEPTED = "accepted"          # agent finished; records passed quote checks
    REJECTED = "rejected"          # agent rejected / zero verified yield
    FAILED = "failed"              # fetch failed / unusable agent output

class PaperResult(BaseModel):
    external_id: str               # "pubmed:12345" or "pdf:<sha1[:12]>"
    title: str
    authors: list[str] = []
    year: int | None = None
    source: str                    # "pubmed" | "pdf"
    doi: str | None = None
    url: str | None = None
    status: PaperStatus
    stop_reason: str | None        # accepted | agent_rejected | fetch_failed |
                                   # zero_yield | decide_unparseable | graph_error |
                                   # step budget exhausted (N steps)
    records: list[dict] | None     # best-effort extracted records (JSON objects)
    record_count: int = 0
    triage_reason: str | None      # why the ranker selected it (query path)
    error: str | None

class RunRequest(BaseModel):
    query: str
    context: ExtractionContext
    dataset_name: str | None = None    # must be pre-registered; else 400
    log_prompts: bool = False          # persist every raw LLM call for debugging
    alignment_template: AlignmentTemplate | None = None
    alignment_enabled: bool | None = None  # tri-state: None=inherit dataset default,
                                           # False=force off, True=require template

class AlignmentFieldMapping:
    """Maps alignment inputs to extraction field names (matched case-insensitively)."""
    mutation: str                      # required; e.g. "Mutation"
    protein: str                       # required; e.g. "Protein"
    subtype: str | None = None         # optional; e.g. "Subtype"
    neutral_strain: str | None = None  # optional background strain name
    numbering_hint: str | None = None  # optional numbering scheme hint

class AlignmentReferences:
    """Reference sequences the extracted mutations are aligned against."""
    global_fasta: str                  # required FASTA text (>=1 record)
    subtype_fasta: str | None = None   # optional per-subtype FASTA text

class AlignmentTemplate:
    """User-filled template controlling the optional sequence-alignment stage."""
    mapping: AlignmentFieldMapping
    references: AlignmentReferences
    output_fields: list[str] = []      # subset of ALLOWED_ALIGNMENT_OUTPUT_FIELDS

    # from_dict(d) -> AlignmentTemplate (ValueError on bad shape)
    # to_dict() -> dict (round-trips through JSON persistence)
    # validate(field_names) -> list[str] (mapped fields must exist in the run's fields)
    # output_columns() -> ["status", *output_fields] (status always included)

# ALLOWED_ALIGNMENT_OUTPUT_FIELDS: inferred_numbering, paper_position,
# background_position, global_position, global_reference_aa, background_aa,
# mutant_aa, global_mutation_1letter, global_mutation_3letter, accession,
# identity, coverage, confidence, warnings

class RunResult(BaseModel):
    run_id: str
    status: RunStatus
    input_type: Literal["query", "pdf"]
    query: str | None
    reformulated_query: str | None
    context: ExtractionContext
    dataset_name: str | None
    domain: str | None             # detected domain pack, e.g. "virology"
    papers: list[PaperResult]
    total_papers: int = 0
    total_records: int = 0         # records from accepted papers
    total_failed: int = 0          # papers that ended in PaperStatus.FAILED
    llm_calls: int = 0             # live usage counters
    llm_tokens: int = 0
    llm_duration_ms: int = 0
    error: str | None
    created_at: str | None
    completed_at: str | None
    duration_ms: int | None

class PipelineEvent(BaseModel):
    timestamp: str
    run_id: str
    stage: str                     # query | rank | fetch | extract | critique | agent | dataset | run
    paper_id: str | None
    event_type: str                # start | success | failure | decision | info | warn
    message: str
    context: dict = {}
    severity: str = "info"

class DatasetCreate(BaseModel):
    name: str                      # sanitized: [a-zA-Z0-9_-]{1,64}
    description: str | None = None
    fields: list[ExtractionField]  # columns created for extracted values
    metadata_fields: list[str] = ["external_id", "title", "year", "doi"]
```

Validation rules: `RunRequest.query` non-empty; `context.fields` non-empty; field names unique and matching `[A-Za-z][A-Za-z0-9_]*`. PDF runs reject if any upload fails magic-byte check.

---

## 6. API contract

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/runs` | Start a query run. Body: `RunRequest`. Returns `RunResult` (status `pending`). |
| `POST` | `/api/runs/pdf` | Start a PDF run. Multipart: `files` (1..N PDFs) + `context` (JSON string) + optional `dataset_name`, `log_prompts`. Returns `RunResult` (status `pending`). |
| `GET` | `/api/runs/{run_id}` | Current `RunResult` (papers fill in as they finish). |
| `GET` | `/api/runs/{run_id}/events?since=0` | Ordered event list for progress monitoring. |
| `POST` | `/api/runs/{run_id}/cancel` | Cooperative cancel; returns updated `RunResult`. |
| `GET` | `/api/runs` | Recent runs (id, status, query, counts, timestamps). |
| `POST` | `/api/datasets` | Register a dataset. Body: `DatasetCreate`. 409 if name exists. |
| `GET` | `/api/datasets` | List datasets with row counts. |
| `GET` | `/api/datasets/{name}/records?limit=&offset=` | Paged records. |
| `GET` | `/api/datasets/{name}/alignment-template` | Saved default template (`{name, alignment_template}`; `null` when unset). |
| `PUT` | `/api/datasets/{name}/alignment-template` | Validate + save a template as the dataset default. |
| `DELETE` | `/api/datasets/{name}/alignment-template` | Clear the saved template. |
| `GET` | `/api/health` | `{status, llm_configured, db_ok}`. |

**Example query run**
```json
POST /api/runs
{
  "query": "influenza HA mutations affecting antigenic drift",
  "context": {
    "goal": "Collect amino-acid substitutions in influenza HA reported to affect antigenic properties",
    "fields": [
      {"name": "Mutation", "description": "Amino-acid substitution as [Ref][Position][Mut], e.g. E327G"},
      {"name": "Protein", "description": "Viral protein carrying the mutation, e.g. HA"},
      {"name": "Effect", "description": "Reported effect, e.g. antigenic drift, virulence"}
    ],
    "multi_record": true
  },
  "dataset_name": "ha_mutations",
  "log_prompts": false
}
```

**Example result fragment**
```json
{
  "run_id": "…", "status": "completed", "domain": "virology",
  "papers": [
    {"external_id": "pubmed:31461543", "title": "…", "status": "accepted",
     "records": [{"Mutation": "E327G", "Protein": "HA", "Effect": "antigenic drift"}], "record_count": 1},
    {"external_id": "pubmed:28656966", "title": "…", "status": "force_stopped",
     "stop_reason": "per_paper_budget_exhausted", "records": [{"Mutation": "N156K", "Protein": "HA", "Effect": null}],
     "record_count": 1, "error": "[force_stopped] per_paper_budget_exhausted — best-effort result kept"}
  ],
  "total_papers": 2, "total_records": 1
}
```

Errors: `400` validation (missing query/context, bad PDF, unknown dataset), `404` unknown run/dataset, `409` duplicate dataset.

---

## 7. Database schema (SQLite, `db.py`)

```sql
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    input_type TEXT NOT NULL,            -- query | pdf
    query TEXT,
    reformulated_query TEXT,
    context TEXT NOT NULL,               -- JSON ExtractionContext
    dataset_name TEXT,
    domain TEXT,
    total_papers INTEGER DEFAULT 0,
    total_records INTEGER DEFAULT 0,
    error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP,
    duration_ms INTEGER
);
CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
    external_id TEXT NOT NULL,
    title TEXT, authors TEXT, year INTEGER, source TEXT, doi TEXT, url TEXT,
    status TEXT, stop_reason TEXT,
    records TEXT,                        -- JSON array
    triage_reason TEXT, error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
    stage TEXT NOT NULL, event_type TEXT NOT NULL, message TEXT NOT NULL,
    paper_external_id TEXT, context TEXT, severity TEXT DEFAULT 'info',
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS agent_steps (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
    paper_external_id TEXT, step_type TEXT, step_num INTEGER, job_step_num INTEGER,
    action TEXT, tool_args TEXT, tool_result_summary TEXT, reasoning_text TEXT,
    duration_ms INTEGER, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS llm_calls (          -- only when log_prompts=true
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT REFERENCES runs(run_id) ON DELETE CASCADE,
    paper_external_id TEXT, call_type TEXT, chunk_index INTEGER, record_index INTEGER, field_name TEXT,
    system_prompt TEXT, user_prompt TEXT, raw_response TEXT,
    duration_ms INTEGER, error TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS datasets (
    name TEXT PRIMARY KEY,
    description TEXT,
    fields TEXT NOT NULL,                -- JSON [{name, description}]
    metadata_fields TEXT NOT NULL,       -- JSON array
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

Dataset record tables are created lazily on first write: table name `ds_{name}`, columns = sanitized field names (`[^A-Za-z0-9_]` → `_`) as `TEXT` + metadata columns (`external_id TEXT, title TEXT, year INTEGER, doi TEXT, run_id TEXT, record_index INTEGER, extracted_at TEXT`). Columns are additive-only (`ALTER TABLE ADD COLUMN` when new fields appear). Retention sweep deletes `events`/`llm_calls` older than `EVENT_RETENTION_DAYS`.

All SQLite access from async code goes through `asyncio.to_thread` (routes and the graph are async; SQLite is sync).

---

## 8. Core engine spec

### 8.1 LLM client (`llm/client.py`)
- Single `chat(messages, max_tokens=8000, reasoning_effort=None) -> str` choke point.
- POST to `LLM_URL` with `{"model", "messages", "max_tokens", "temperature": 0.0, "reasoning_effort"?}`; `Authorization: Bearer` header when `LLM_API_KEY` set.
- **Empty-response retry:** if `finish_reason == "length"` and content empty (reasoning consumed the cap), retry once with `max_tokens × 3`; second failure raises `LLMEmptyResponseError`.
- Per-run usage counters keyed by run_id (calls, failed_calls, tokens, duration_ms), capped at 500 tracked runs; surfaced on `RunResult` by the API layer.
- `reformulate_query(query) -> list[str]`: fixed prompt — "produce 3-6 concise search query variants suitable for PubMed" — JSON array of strings; falls back to `[query]` on any failure.

### 8.2 Robust parsing (`llm/parsers.py`)
- `strip_think_block`: remove `<think>...</think>` (reasoning models).
- `strip_json_fence`: remove ```` ```json ```` fences.
- `try_repair_truncated_json`: string-aware bracket balancing for max_tokens truncation.
- `parse_json_object(content) -> dict`: think-strip → fence-strip → parse → repair → last-resort balanced-object scan; raises on total failure.
- `parse_json_lines(content) -> list[dict]`: per-line JSON objects for multi-record rolling extraction; tolerates sentinel `NO_NEW_RECORDS`.

### 8.3 PubMed search (`sources/pubmed.py`)
- E-utilities `esearch.fcgi` (`db=pubmed`, `term`, `retmax=min(pool, 200)`, `retmode=json`) → `efetch.fcgi` (`retmode=xml`) parsing PMID, title, abstract, authors, year, DOI.
- Build `Paper` objects with `external_id=f"pubmed:{pmid}"`, `source="pubmed"`.
- All requests paced by an async NCBI limiter (`NCBI_MAX_RPS`, one slot per 1/rps seconds across coroutines).
- Dedupe by DOI then normalized title (lowercase alphanumerics only).

### 8.4 LLM relevance ranking (`engine/ranker.py`)
One bounded LLM call per run (not part of agent step budgets). Input: pool of `{external_id, title, abstract[:1200]}`. Fixed prompt:

```
You are ranking a pool of candidate papers by title and abstract only (no full text yet) for
relevance to the extraction goal below.

End goal for this extraction: {goal}
User query: {query}

Candidate pool ({n} papers):
1. external_id='pubmed:…' title='…'
   abstract: …

Select ONLY papers genuinely relevant to the goal, ordered most-relevant first, up to {N} papers.
Reject off-topic, review-only, or insufficiently relevant papers. If fewer than {N} are relevant,
select only those.

Respond ONLY with a single flat JSON object of this exact shape:
{"selected": [{"external_id": "...", "reason": "..."}], "rejected_note": "..."}
"selected" must use the exact external_id strings shown above, ordered by relevance (most relevant first).
```

Parse with `parse_json_object`; map picks back to Papers (cap N); on failure or empty picks, fall back to the first N candidates and emit a warn event. Store each pick's `reason` as `triage_reason`.

### 8.5 Full-text fetcher (`fetcher.py`)
Fixed plumbing for the query path (PDF path bypasses it). Candidate URL chain per paper, first success wins:
1. NCBI efetch PMC body (only when a PMCID resolves via `elink.fcgi` `pubmed_pmc` linkname — never citing-paper links)
2. Europe PMC fullTextXML `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC{pmcid}/fullTextXML`
3. Unpaywall OA PDF resolution by DOI (`https://api.unpaywall.org/v2/{doi}?email=…`)
4. Europe PMC PDF render, then any `paper.url`
- HTML/XML → tag stripping; PDF bytes → PyMuPDF (shared `pdf_text.extract_text`).
- Bot-gate interstitials detected by marker phrases ("just a moment", "captcha", …) → retry in place up to 5× with 2 s delay.
- Emit per-attempt debug events; `FetchResult(text, char_count, content_type, attempts, error)`.

### 8.6 PDF ingestion (`pdf_text.py` + runs API)
- `extract_text(data: bytes) -> tuple[str | None, str | None]`: PyMuPDF `fitz.open(stream=data, filetype="pdf")`, join per-page `get_text()`; empty doc → `(None, "empty_pdf")`; exceptions → `(None, "pdf_parse_error:{type}")`.
- Upload validation: `Content-Length` ≤ `UPLOAD_MAX_BYTES`; first bytes start with `%PDF-`; else 400.
- Each uploaded PDF becomes one `Paper` (`external_id=f"pdf:{sha1[:12]}"`, `source="pdf"`, title = first non-empty line of extracted text truncated to 120 chars, `full_text` set immediately — no fetch step; the agent's `fetch` action is a no-op that returns "already present").

### 8.7 Domain knowledge injection (`domain/`)
- Packs are YAML files in `domain/packs/`. Schema:
```yaml
name: virology
triggers: [virus, viral, influenza, dengue, flavivirus, zika, sars-cov, coronavirus, hiv,
           hemagglutinin, neuraminidase, serotype, antigenic, mutation, substitution, strain, pathogen]
domain_knowledge: |
  <multi-line factual brief injected verbatim into extraction/critique/decide prompts>
```
- `detect(text) -> str | None`: score = count of trigger keyword hits (case-insensitive) in goal + field names/descriptions; highest score wins, None below 1 hit.
- Injection: the detected pack's `domain_knowledge` block is appended to every extraction, critique, reviewer, targeted-fix, and decide system prompt under a fixed header:
  `\n\nDOMAIN BACKGROUND (context to interpret the paper correctly; do not extract facts from this section):\n{knowledge}\n`
- This runs entirely backend-side — the caller never sends domain text.

**Virology pack `domain_knowledge` (initial content):**
```
- Viruses are described by subtype/serotype (e.g. H3N2 influenza, DENV2 dengue) and by segment/gene/protein
  (e.g. HA, NA, PB2, NS1 for influenza; E, prM, NS1, NS5 for flaviviruses).
- Protein-level variation is usually reported as an amino-acid substitution written [Ref][Position][Mut],
  e.g. E327G = glutamate at position 327 replaced by glycine. Positions refer to the protein as numbered in
  the paper (numbering schemes differ between strains and serotypes). Combination notations like "K156E/N158D"
  describe multiple substitutions; each substitution is one record.
- Amino acids appear as single uppercase letters (A/C/D/E/F/G/H/I/K/L/M/N/P/Q/R/S/T/V/W/Y) or three-letter
  codes; normalize to single letters.
- Common reported effects: altered virulence, antigenic drift / immune escape (changed recognition by
  antibodies or sera), host-range change, drug/resistance changes, receptor-binding changes, replication
  fitness. Effects may be stated qualitatively ("reduced neutralization by mAb 2D1") or quantitatively
  (fold-change in titer, HAI, IC50).
- Antibody-related context: monoclonal antibodies (mAb) and sera target antigenic sites; mutations in or near
  an antibody's epitope that change binding/neutralization are antigenically relevant even when the paper
  does not use the word "antigenic".
- Evidence types: experimental (reverse genetics, neutralization/HAI/binding assays, animal models),
  computational/structural, surveillance/sequencing, and reviews (secondary sources citing other studies).
- If a paper reports a mutation without stating an effect, keep the record with a null effect rather than
  guessing. If the paper is about a different pathogen or has no protein-level data, it is irrelevant.
```

### 8.8 Fixed default prompts (`engine/prompts.py`)
All prompts are constants parameterized ONLY by the extraction context (goal, fields, multi_record) and runtime state (feedback, known records). No user-authored prompt text exists anywhere.

Shared fragments:
- `field_lines` = for each field: `- {name}: {description}`
- `domain_block` = §8.7 injection (empty when no domain detected)
- `feedback_line` = `Previous attempt had issues — fix them:\n{issues}` when re-extracting after critique

**Extraction, single record:**
```
You extract structured information from scientific paper text.
{domain_block}
User's end goal: {goal}
Extract the following fields:
{field_lines}
Respond ONLY with a single flat JSON object shaped exactly like this (values are placeholders,
use null if a field isn't found):
{"Field1": "...", "Field2": "..."}
Every value must be a plain JSON string or null — never a list, never a nested object.
{feedback_line}
```

**Extraction, multi record:**
```
You extract structured information from scientific paper text. This paper may describe MULTIPLE
distinct instances of what you're extracting — extract ONE record per distinct instance, not just
the first one you find. If no instances are present, DO NOT create a fake record.
{domain_block}
User's end goal: {goal}
For each instance, extract these fields:
{field_lines}
Respond in JSON Lines format: one flat JSON object per line, and nothing else on that line. Do NOT
wrap the objects in a JSON array — no surrounding [ ] brackets, no commas between lines. Each line
must be an independently valid JSON object shaped like: {"Field1": "...", ...}
(one line per instance found; a single instance = a single line).
Every field value must be a clipped JSON string or null — never a list, never a nested object.
{feedback_line}
```

**Rolling variants** (text > `EXTRACTION_TEXT_LIMIT`; chunks of `EXTRACTION_CHUNK_SIZE` with `EXTRACTION_CHUNK_OVERLAP` tail overlap):
- Multi: same as above plus "You are extracting from ONE SECTION of a longer paper. Already-found {identity_field=first field} values (do NOT re-report unless this section adds materially different detail): {list}. If this section has NO new instances, respond with exactly: NO_NEW_RECORDS"
- Single: "Already extracted so far (null = not yet found): {current JSON}. Repeat unchanged values; fill nulls; only overwrite when this section is clearly more specific/correct."

**Critique (single / multi):**
```
You are critiquing a previous extraction attempt against the full source text.
{domain_block}
User's end goal: {goal}
The extraction was meant to capture:
{field_lines}
Check for: missed information present in the text, hallucinated values not supported by the text,
incomplete or vague answers, and any value that violates the field descriptions above.
Respond ONLY with a single flat JSON object of this exact shape:
{"critique": "...", "confidence": 0.0, "field_issues": {"field_name": "what is wrong with it"}}
"critique" is 1-3 sentences. "confidence" is 0.0-1.0 for completeness+accuracy (1.0 fully correct).
"field_issues" lists ONLY wrong/missing/hallucinated fields with a short reason each; {} if all correct.
```
Multi variant: records shown as a JSON array; `field_issues` keyed by record index as a string (`"0"`, `"2"`); confidence covers the whole set. Parse-failure handling: ask for `confidence`/`field_issues` before `critique` in the example, repair truncated JSON, salvage confidence by regex, one retry at 2.5× tokens; if still missing, confidence = None (never fake 0.0).

**Terminal reviewer (single / multi)** — after accept gate, cannot trigger more work:
```
You are the final reviewer for a completed extraction. The extraction/critique loop has already
finished — you cannot send it back for more work. Give a final verdict on the record set below,
judged against the full source text.
{domain_block}
User's end goal: {goal}
The records were meant to capture:
{field_lines}
Judge the record set as a whole: are the records real instances from the text (not hallucinated or
duplicated), are the values supported by the text, is anything important missing?
Respond ONLY with: {"verdict": "accept", "notes": "...", "field_issues": {...}}
"verdict" is exactly one of: "accept" (usable as-is), "flag" (usable, specific problems a human
should see), "reject" (fundamentally wrong — hallucinated records, wrong subject, mostly fabricated).
```
Multi variant batches records (10 per call) and merges verdicts; unparseable verdict → "flag".

**Targeted fix** — re-extract ONE field of ONE record:
```
The source text describes multiple distinct instances. You previously extracted one specific
instance, identified by these already-confirmed fields:
{anchor_lines}          # the record's other non-null fields
Only the following field(s) of THAT SAME instance need to be re-extracted:
{field_lines for the target field}
Why they need fixing: {reason}
Respond ONLY with a single flat JSON object shaped like {"Field": "..."} (null if not found).
```
Single-record variant omits the anchor block. When full text exceeds `EXTRACTION_TEXT_LIMIT`, locate the most relevant chunk(s) by scoring chunk keyword overlap with the anchor values and send only those.

**Decide prompt (per agent step):**
```
You are autonomously extracting structured data from ONE scientific paper, one decision at a time.
You choose the next action; the caller executes it and shows you the updated state, then asks you
to decide again — repeat until you accept the result or run out of steps.
{domain_block}
End goal: {goal}
Fields to extract:
{field_lines}
Current state:
{state_json}            # paper_title, has_full_text, extracted_data, last_critique,
                        # critique_is_current, stalled_fields, step, max_steps,
                        # blocked_last_accept_reason
Available actions:
- "fetch": fetch this paper's full text (do this first if has_full_text is false).
- "extract": run a full extraction pass over the fetched text.
- "critique": have a reviewer check the current extraction against the source text.
- "targeted_fix": re-extract ONE specific field. args must include {"field": "...", "reason": "..."}
  (and "record_index" for multi-record). Prefer targeted_fix over a full re-extract when
  last_critique.field_issues names specific fields.
- "accept": finalize the current extraction as done. Only choose this once the extraction is
  genuinely complete and supported by the text.
- "reject_paper": abandon this paper entirely (e.g. irrelevant or unfetchable).
Respond ONLY with a single flat JSON object of this exact shape:
{"action": "fetch", "args": {}, "reasoning": "..."}
"reasoning" must be one short sentence. Do not repeat an action that already failed with no new
information — pick a different action instead.
```
Appended hard rules (code-owned): never fetch when `has_full_text`; never critique when `critique_is_current`; never targeted_fix a stalled field; if critique confidence is below `AGENT_MIN_CONFIDENCE` (>0), do not accept — fix flagged fields first.

### 8.9 LangGraph agent loop (`agent/extraction_agent.py`)
State (`AgenticGraphState` TypedDict, total=False): `records, issues, last_action, last_result_summary, invalid_action_streak, forced_critique, steps, halt, finish_reason, tool_counts, decision, review_repair_used, pre_repair_snapshot, repair_stalls, records_deleted_last_repair, accepted, quarantined`. Heavyweight objects (LLM client, RunState, paper, extraction context, domain knowledge, full text) live in a module-level `AgenticCtx` dataclass injected into `_AGENTIC_CTX_HOLDER` before the graph runs — the graph state stays JSON-serializable.

Nodes and edges:
```
decide →(route_after_decide)→ tool_execute | review_repair | finalize | decide (retry) | END (cancelled)
tool_execute → decide
review_repair → decide
finalize → END
```
Recursion limit = `agent_max_steps_per_paper * 2 + 10`.

**decide:** cancel check first (`halt="cancelled"`); then step budget (`halt="budget"` when `steps >= agent_max_steps_per_paper`). Builds a compact state view (`_view`), calls the decide prompt (`call_type="agentic_decide"`, max_tokens 1000), parses JSON via `_parse_decision` → `{"action", "args", "reasoning"}`. Unparseable or illegal actions increment `invalid_action_streak`; at 2 consecutive failures `forced_critique=True` locks the menu to `[critique, finish]`. Every decision is persisted to `agent_steps` and emitted as an event.

**route_after_decide:** `halt` → `finalize` (budget) or END (cancelled); missing decision → `decide`; `finish` → `finalize`; `review` when not yet used → `review_repair`; illegal action → `decide`; otherwise → `tool_execute`.

**_legal_actions:** `extract` while `records` is empty OR `records_deleted_last_repair > 0` (the last repair deleted record(s), so a rebuild may be warranted); `review` hidden once `review_repair_used`; `forced_critique` locks to `[critique, finish]`; otherwise `[lookup, critique, repair, review, finish]`.

**tool_execute:** dispatches one action via `agent_tools` (extract / critique / repair / review / lookup), fail-soft per action. `critique` drops op=delete issues whose `evidence` is not a verbatim quote from the source text (`_drop_unsupported_deletes`) and reports the drop in the summary. After `extract`/`repair` the auto-checks run: drop `_deleted` records, drop records with no domain field set (`_record_is_empty` — chunk-level extraction can emit all-null placeholders), dedupe by identity key with null-fill merge (duplicates fill nulls on the surviving record instead of being dropped), re-stamp `record_id`s. `repair` sets `records_deleted_last_repair` to the number of content-bearing `_deleted` records (empty records don't count — deleting a placeholder is cleanup, not data loss; reset to 0 by `extract`); the decide view exposes it so the manager can see deletions and re-extract if warranted. `review` snapshots the records first (`pre_repair_snapshot`). `critique` clears `forced_critique`. Tool usage is counted in `tool_counts`.

**repair resolution semantics:** `agentic_repair` returns the set of *resolved* issue keys — every issue the LLM adjudicated, i.e. `status="applied"` **and** `status="skipped"`. A skip is a final answer ("the text does not state this value"), so `tool_execute` drops skipped issues from `issues` too; keeping them open made the decide loop re-offer the same issue until the step budget was exhausted. Auto-checks re-run only when at least one issue was resolved (`changed = bool(resolved)`). A repair that resolves nothing (unparseable response, unknown record ids) increments `repair_stalls`; after two consecutive no-op repairs the remaining issues are dropped with a warning so the loop can finish. `repair_stalls` resets to 0 on any successful resolution.

**review_repair:** one-shot reviewer-driven repair pass. Builds issues from stamped reviewer verdicts (reject → delete record; flag → re-extract the field), runs `agentic_repair` once (its resolved set is ignored here — the snapshot comparison decides), re-runs `agentic_review`, and keeps the repaired records only if the verdicts strictly improved (`verdicts_improved`); otherwise restores `pre_repair_snapshot`. Sets `review_repair_used=True` either way.

**finalize:** runs the quote check (`_quote_check_records`: mutation-shaped first-field values must have their position present in the text; other values must appear verbatim under loose normalization) and `_finalize`: failing records are quarantined (kept in output with `_quarantine_reason`: reviewer flag/reject, error, quote check, or mutation schema violation), survivors are accepted. Budget halts set `finish_reason="step budget exhausted (N steps)"`.

**run_paper_agent** returns `(status, records, error, job_steps)`: `no_full_text` → `("failed", [], "no_full_text")` with no LLM call; graph exception → `("failed", [], "agentic graph error: …")`; cancelled → `("failed", [], "cancelled")`; success → `("accepted", accepted + quarantined, finish_reason)`. Status strings are the lowercase `PaperStatus` enum values.

### 8.10 Anti-hallucination verification (`engine/verify.py`) — runs FIRST, on raw extracted values
Applied at accept, **before any normalization**, so checks run against exactly what the LLM extracted from the full text:
- For every record, if the value of the FIRST field looks like a mutation (`[A-Za-z]\d+[A-Za-z]`), its numeric position must appear as a standalone token in the source text (positional check — tolerant of notation differences like `Glu327Gly` vs `E327G`); otherwise the first-field value must appear verbatim in the text under a loose normalization (NFKC fold, strip whitespace/hyphen variants/soft hyphen, case-insensitive).
- Failing records are dropped with a warn event; if all records fail, the paper is `rejected`/`zero_yield` with unverified records kept in `records` and an explanatory `error`. Null/empty first-field values pass.
- This check is always on (it is the pipeline's hallucination floor) and is domain-agnostic. Because it runs on raw values, it also catches LLM-side formatting drift (e.g. three-letter codes, prefixed notation) that a normalize-first order would silently "fix" and mask.

### 8.11 Deterministic normalization (`engine/normalize.py`) — runs SECOND, only on verified records
Applied to the records that survived §8.10, before the terminal reviewer and output/dataset write:
- NA-like strings (`na, n/a, none, null, nan, unknown, not applicable, not stated, not reported, not found, not available, ""`) → JSON `null`.
- Mutation-shaped values (`^[A-Za-z]\d+[A-Za-z]$` or `prefix-E327G`) → strip prefixes, uppercase ref/mut letters; combination `X1A/Y2B` splits into one record per substitution (multi-record only).
- Amino-acid names/three-letter codes → single uppercase letter.
- Duplicate records dropped by identity key (first field's normalized value).
- Whitespace collapse on all string values.

### 8.12 Orchestrator (`pipeline/orchestrator.py`)
```
async def execute_run(state, context, input):   # executed as an asyncio task
    persist run row; emit run start
    if input is query:
        status=RANKING; variants = reformulate_query(query)   # fixed, failure → [query]
        pool = pubmed.search(variants, limit = N * SEARCH_POOL_MULTIPLIER)
        selected = rank_papers(client, state, pool, target = N + 2)   # +2 fetch-failure buffer
        status=FETCHING; fetch full text for selected (semaphore FETCH_CONCURRENCY)
        trim to N; record failed fetches as per-paper FAILED rows
    else:  # pdf
        papers = uploaded PDFs (full_text already set)
    status=EXTRACTING
    for paper in papers (sequential; check cancel between papers):
        status, records, error, job_steps = run_paper_agent(state, context, paper)
        persist paper row with status/records/error
    write accepted records to dataset (if dataset_name)
    status=COMPLETED (or FAILED on fatal error / CANCELLED)
```
Sequential per-paper processing bounds LLM concurrency; fetches for the query path are already done before extraction, and PDF runs skip fetching entirely.

---

## 9. Datasets (`pipeline/dataset_store.py`, `api/datasets.py`)
- `POST /api/datasets` validates name (`[a-zA-Z0-9_-]{1,64}`), creates the `datasets` registry row; the record table `ds_{name}` is created lazily on first write (or eagerly — either is fine, but do it in one place).
- During a run with `dataset_name` set: only records from `accepted` papers are written, one row per record, with metadata columns; `record_index` = position within the paper; `extracted_at` = ISO timestamp. Unknown dataset → 400 at run submission. Writes happen once at end-of-run (not per paper) inside `asyncio.to_thread`.
- `GET /api/datasets/{name}/records` returns `{name, count, records: [...]}` with `limit`/`offset`.

### 9.1 Sequence alignment stage (optional, `pipeline/alignment_stage.py`)
Runs after extraction (and after the dataset write) when enabled. Fail-soft: any
problem is reported via `RunResult.alignment` (`AlignmentRunSummary`) and
`alignment_*` events, never raised into the run.

**Enabling.** A run carries `alignment_template` + tri-state `alignment_enabled`
(`None` = inherit the dataset's saved default, `false` = force off, `true` =
require a template). The per-run template wins over the dataset default. The
template is validated against the run's extraction field names at submission
(mutation/protein required and must exist; optional mapped fields must exist if
provided; `output_fields` must be a subset of the allowed list) — violations → 400.

**Template.** See §5 (`AlignmentFieldMapping` / `AlignmentReferences` /
`AlignmentTemplate`). The user fills in: (1) which extracted fields feed the
alignment (mutation + protein required; subtype/neutral strain/numbering hint
optional), (2) reference sequences as FASTA text (global required, subtype
optional), (3) which mapper outputs to append (`status` is always included).

**Execution.** `_build_extracted_records` collects accepted, non-quarantined
records (`_quarantine_reason` key skipped) that have both mapped fields, keyed
`{external_id}#{record_index}`. Reference FASTA text is written to
`cache/alignment/{run_id}/references_global.fasta` (+ `references_subtype.fasta`)
for traceability, then the `seq_alignment` mapper runs (MAFFT preflight, NCBI
cache, background resolution) with artifacts (JSON/CSV/log) under the same dir.
Results merge as `alignment_{column}` keys into the run-JSON records (blank for
unmapped records) and as `alignment_{column}` TEXT columns on the dataset rows
via `ensure_alignment_columns` / `update_alignment_results`. The `seq_alignment`
logger level is set from the template's `log_level` before the per-run file
handler is attached, so `mapper_{run_id}.jsonl` is populated. A shared,
human-readable `logs/sequence_alignment/alignment.log` also accumulates every
run's alignment activity (same line style as `logs/windshear.log`, with the
structured event fields appended as `key=value`); the handler is idempotent, so
repeated runs never duplicate lines.

**Ambiguous numbering.** When numbering inference ties between hypotheses
(e.g. `sequential(+0)` vs `plus1(+1)` both explain the mutation) and the
subtype panel also misses, the mapper computes the result for **each tied
hypothesis** instead of leaving the fields blank: per-field values are joined
with a comma in hypothesis order (e.g. `global_mutation_1letter` =
`A27V,M28V`), the first hypothesis fills the scalar `background_position` /
`global_position` columns, and the status stays `ambiguous` with a warning
listing the hypotheses. Plain `numbering_unresolved` failures are unchanged.

**Reference selection & fallback.** Global references are matched by **protein
only** — subtype is ignored (an H5N1 M2 paper can use an H1N1 M2 global
reference); the longest matching record wins, ties broken by smallest id. The
subtype panel is stricter: a candidate must match **both subtype and protein**.
The mapper first tries the paper's neutral-strain background sequences; if the
background reproduces the reported residue it resolves normally. If the
background has a different residue at the position, or numbering cannot be
resolved even with backgrounds, the mapper falls back to the subtype panel
(`select_fallback`: requires `residue(position) == reported residue`, tie-break
exact subtype → exact protein → length closest to median → smallest id). A
panel hit yields `resolved_fallback`; a panel miss keeps the original failure
status (`numbering_unresolved` / `ambiguous`) with the miss reason appended.
Records with no background sequences go straight to the panel and report
`strain_not_found` if it also misses.

**CLI.** `run_round.py --alignment-template PATH` (JSON file; enables alignment)
or `--no-alignment` (force off); the run summary prints the alignment status line.

---

## 10. Events & observability
- `EventEmitter` keeps an in-memory list per run (cap 2000) mirrored onto `RunResult.events`-adjacent state and persists every event row to SQLite.
- Stages emitted: `query` (reformulation), `rank` (pool size, picks + reasons), `fetch` (per-attempt debug lines, success/failure), `extract` (per-call success/failure, record counts), `critique` (confidence, field issues), `agent` (every decide action + reasoning, budget events), `dataset` (rows written), `run` (start/complete/fail/cancel).
- LLM usage counters (calls/tokens/duration) attached to `RunResult` by the API layer from `llm/client.py`.
- `logs/agent/{run_id}.log`: human-readable block log of every raw LLM response (decide/extract/critique/reviewer) — uncapped, for debugging.

---

## 11. Test frontend (`testpage/`)
Single static page served by FastAPI at `/` (mounted last so `/api/*` wins). Plain HTML + JS, no build:
- Section 1 "PDF run": file input (multiple PDFs), goal textarea, dynamic fields editor (name + description rows, add/remove), multi_record checkbox, Submit → `POST /api/runs/pdf` (FormData).
- Section 2 "Query run": query input, same fields editor, dataset name (optional), Submit → `POST /api/runs`.
- Section 3 "Run monitor": run id input + poll `GET /api/runs/{id}` every 2 s; show status, per-paper status badges, live event log (from `/events`), and final JSON in a `<pre>`; Cancel button.
- Sections 4 "Datasets": create form + list + records viewer.
- Section 5 "Sequence alignment (optional)": enable checkbox, five mapping
  dropdowns populated from the active fields editor (mutation/protein required),
  global + subtype FASTA textareas, output-field checkboxes, and dataset-scoped
  Save/Load/Clear of the template via the alignment-template endpoints. Both
  run sections submit the template when enabled.
No framework, no build step, no styling framework beyond minimal CSS.

---

## 12. Build order

1. **Scaffold** — package layout, `requirements.txt`, `config.py`, `db.py`, `main.py` with health endpoint; boot check.
2. **LLM plumbing** — `llm/client.py`, `llm/parsers.py`, `llm/chunking.py`; unit-test parsing against fenced/truncated/think-block samples.
3. **Models + registry + events** — `models.py`, `pipeline/state.py`, `events.py`, `registry.py`, `persistence.py`.
4. **Domain system** — `domain/domains.py`, `packs/virology.yaml`; test detection.
5. **Prompts** — `engine/prompts.py` exactly as §8.8.
6. **Ingestion** — `pdf_text.py`, `sources/pubmed.py`, `fetcher.py`, `engine/ranker.py`.
7. **Agent graph** — `agent/agent_tools.py`, `agent/extraction_agent.py` (LangGraph decide → tool_execute → finalize).
8. **Orchestrator + APIs** — `pipeline/orchestrator.py`, `api/runs.py`, `api/datasets.py`; wire into `main.py`.
9. **Test page** — `testpage/`.
10. **Validate** — see §13.

---

## 13. Validation checklist
- `python -m py_compile` every module.
- Boot: `uvicorn app.main:app` → `/api/health` OK.
- PDF run: upload 1–2 real article PDFs → run completes; JSON shows per-paper records; `_reviewer_verdict` present.
- Query run: real PubMed query → ranking event shows picks with reasons; fetch failures backfilled; ≤ N papers extracted.
- Dataset: register → run with `dataset_name` → rows in `ds_{name}`; unknown name → 400.
- Alignment: enable with a template → run completes → `alignment_*` keys in run-JSON
  records, `alignment_*` columns in the dataset, mapper artifacts under
  `cache/alignment/{run_id}/`, `RunResult.alignment` summary populated; disabled run
  → no alignment keys.
- Cancel mid-run → status `cancelled`, no further LLM calls.
- `log_prompts=true` run → `llm_calls` rows populated.
- Loop protection: force a low-quality extraction (tiny max_tokens) → budget exhaustion → accepted with `finish_reason="step budget exhausted (N steps)"` and best-effort records.

---

## 14. Decisions & gap log (from planning discussion)
1. **multi_record** added to context — fields alone can't express one-record-per-instance vs per-paper.
2. **Full-text fetch kept** as fixed plumbing for the query path (PubMed gives abstracts only).
3. **Query reformulation kept** as a fixed default step (recall aid), not configurable.
4. **N** = `SEARCH_RESULTS_PER_ROUND` config, over-select +2 buffer for fetch failures.
5. **Multiple PDFs** per run supported; each is one paper.
6. **Mutual exclusion**: a run is either PDF or query, never both.
7. **Event stream + usage counters** kept so the driving agent can monitor/steer.
8. **Cancellation** kept (cooperative, checked between papers and steps).
9. **Run history** persisted (runs/papers/events/llm_calls) with retention sweep.
10. **MCP auth** deferred to Phase 2; API is unauthenticated local HTTP until then.
11. **Domain packs** are generic YAML; virology is the first pack; detection is automatic.
12. **Best-effort output**: rejected/force-stopped papers keep their records in the JSON with status + error.
13. **No curation**: reviewer verdicts are stamped into the JSON output only; dataset writes are append-only.
14. **No migration** of stormcutter data; fresh schema.
15. **Verify-then-normalize order**: anti-hallucination verification runs on the raw extracted values first (checks what the LLM actually produced against the full text); deterministic normalization runs only on records that passed verification.
16. **Single extraction path**: Approach A (single long-context pipeline) was removed; the LangGraph decide-loop agent (`app/agent/`) is the only extraction engine, and `run_round.py --approach` remains only as a dataset-naming convention.

## 15. Phase 2 (out of scope now)
MCP wrapping: expose `run_extraction_pdf`, `run_extraction_query`, `get_run`, `get_run_events`, `get_run_results`, `create_dataset`, `list_datasets`, `get_records` as MCP tools over Streamable HTTP from the same FastAPI app; decide auth/API-key story then.
