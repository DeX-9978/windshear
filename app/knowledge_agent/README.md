# Knowledge Agent

A per-paper LangGraph sub-agent that answers targeted questions against a paper's
full text to fill or correct gaps left by first-pass extraction, then patches the
record with full provenance.

```
first-pass extraction -> gap detector -> question_builder -> planner -> navigator
-> reader -> verifier -> router -> merge -> final record
```

## Module layout

| Module | Purpose |
|---|---|
| `contracts.py` | Pydantic contracts: `Gap`, `FieldDef`, `Evidence`, `QuestionResult`, `MergeAction`, `MergeReport` |
| `config.py` | `KnowledgeAgentConfig` (KA_* env vars) |
| `prompt_loader.py` | `{{name}}` replace-based renderer, fail-fast errors, sha256 logging |
| `document.py` | `PaperDocument` protocol, `FlatTextDocument` (heuristic section/table/figure splitting), `document_from_paper` adapter |
| `bm25.py` | BM25 index over overlapping chunks with identifier exact-match boost |
| `tools.py` | `PaperTools`: `list_sections`, `search`, `read_section`, `get_table`, `read_span`; size-bounded outputs with location metadata |
| `state.py` | `KAgentState` TypedDict (subgraph-local state, separate from the parent pipeline state) |
| `nodes.py` | The six nodes + finalize; deterministic quote-existence and schema checks |
| `llm_io.py` | JSON parsing with schema validation and exactly one bounded repair attempt; tool-call bridging |
| `graph.py` | Subgraph builder + per-paper rounds loop (`run_knowledge_agent`) |
| `merge.py` | `merge_results` with configurable overwrite policy and provenance |
| `gap_detector.py` | Default heuristic gap detector (replace with your own) |
| `eval.py` | Evaluation harness + single long-context baseline runner |

## Configuration

All configuration is via `KA_*` environment variables (defaults in parentheses):

| Variable | Default | Meaning |
|---|---|---|
| `KA_ENABLED` | `false` | Gate in `orchestrator.execute_run` |
| `KA_MAX_ROUNDS` | `2` | Gap-filling rounds per paper (hard cap) |
| `KA_MAX_STEPS_PER_QUESTION` | `8` | Navigator tool-step budget per question |
| `KA_MAX_REFORMULATIONS` | `2` | Reformulate-and-search-again budget per question |
| `KA_TOP_K` | `5` | Search results per query |
| `KA_TOOL_RESULT_MAX_CHARS` | `4000` | Size bound per tool result |
| `KA_QUESTION_BUILDER_MODE` | `templated` | `templated` or `llm` |
| `KA_MODE` | `retrieval` | `retrieval` (tools only) or `full_text` (full text in context plus tools) |
| `KA_MERGE_POLICY` | `fill_and_correct` | `fill_only` / `fill_and_correct` / `flag_only` |
| `KA_PROMPTS_DIR` | `<repo>/prompts` | Prompt file directory override |
| `KA_TEMPERATURE` | `0.0` | LLM temperature |
| `KA_MAX_TOKENS_*` | per node | Token caps: `READER`, `NAVIGATOR`, `PLANNER`, `VERIFIER`, `QUESTION_BUILDER`, `ROUTER` |

Model name, base URL and API key come from the existing `LLM_*` settings.

## Prompt files

Prompts live in `KA_PROMPTS_DIR` (default `prompts/`): `question_builder.txt`,
`planner.txt`, `navigator.txt`, `reader.txt`, `verifier.txt`, `router.txt`.

Rules:

- Lines starting with `#` are header comments and are stripped by the loader.
  Use them to document placeholders and the expected JSON output schema.
- Placeholders are `{{name}}` and are replaced by simple string substitution
  (not `str.format`), so JSON braces in your prompt need no escaping.
- Non-string placeholder values are injected as JSON.
- The loader fails fast on: missing file (`PromptNotFoundError`), a placeholder
  in the template with no value supplied (`UnknownPlaceholderError`), or a
  supplied value with no placeholder in the template (`MissingPlaceholderError`).
- Every load/render logs the prompt name and its sha256 content hash for
  reproducibility.

Each node's code expects the model to reply with a specific JSON object; the
required schema is documented in each file's `#` header (see the current files
for the exact contracts). Keep those contracts stable when editing wording.

## Running the evaluation

```powershell
python -m app.knowledge_agent.eval --gold gold.json --out report.json [--baseline]
```

Gold set format:

```json
{
  "papers": [
    {
      "paper_id": "p1",
      "title": "...",
      "text": "full paper text",
      "fields": [{"name": "host_species", "description": "...", "type": "string"}],
      "gaps": [
        {"field_path": "host_species", "reason": "missing", "current_value": null,
         "entity_context": {"record_id": "r1", "identity": {"strain": "Victoria"}}}
      ],
      "gold": {"host_species": "human"}
    }
  ]
}
```

`gold` value `null` means the truth is absent from the paper (used for the
correct-abstention metric). `--baseline` additionally runs a single
long-context call with the whole paper for comparison.

Reported metrics per paper: fill rate, precision of filled values,
correct-abstention rate, average steps per question, duration. The report also
includes per-question judgments and an aggregate section.

## Integration

`app/pipeline/orchestrator.py` invokes the agent after first-pass extraction
when `KA_ENABLED=true` and records exist. The merge step patches records
according to `KA_MERGE_POLICY`; every patched field carries provenance
(`source=knowledge_agent`, question id, evidence, confidence, status,
rationale). `not_found` leaves the field untouched and records it as checked;
`conflicting` flags the field with all candidate values.

## Logging

Every node logs at INFO with a `ka ` prefix and `question_id=` /
`field=` context: question built (mode + preview), planner terms, navigator
per-tool-call (tool, args, step/budget, clipped result preview), reader
answer + evidence count + confidence, verifier checks (quote check, schema,
LLM verdict), router decision + budgets, and finalize status. The graph logs
rounds, cache hits, retry queueing, and a final `ka done` meta line
(rounds_used, tool call counts, status breakdown). Merge logs one line per
field action (previous -> new, confidence). Value previews are truncated via
`app.logging_setup.log_preview`; prompt bodies are never logged (per-run
prompt transcripts live in `logs/agent/{run_id}.log`).

## Tests

```powershell
python -m pytest tests\test_knowledge_agent.py -q
```

Covers: prompt loader (rendering, fail-fast errors, header stripping), the
quote-existence check, answer schema validation, router budget enforcement,
merge policies, BM25 search with identifier boost, the document adapter, the
gap detector, tool size bounds, and an end-to-end run on a tiny fixture paper
with a stubbed LLM.
