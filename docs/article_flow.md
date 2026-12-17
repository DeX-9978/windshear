# Article processing flow

End-to-end path of one article through the pipeline (single extraction path: the LangGraph decide-loop agent).

```mermaid
flowchart TB
    subgraph INGEST["1. Ingestion (orchestrator.execute_run)"]
        direction TB
        Q["Query run<br/>MCP: run_extraction_query"] --> REF["Query reformulation<br/>(LLM, 3-6 variants)"]
        REF --> SEARCH["PubMed esearch + efetch<br/>(pool = N x multiplier)"]
        SEARCH --> RANK["LLM relevance ranking<br/>(one call, title+abstract)"]
        RANK --> FETCH["Full-text fetch chain<br/>NCBI efetch PMC -> Europe PMC<br/>-> Unpaywall -> PDF"]
        PDF["PDF run<br/>MCP: run_extraction_pdf"] --> PARSE["PyMuPDF text extraction<br/>(full_text set immediately)"]
        FETCH --> TRIM["Trim to N papers<br/>record failed fetches as FAILED"]
        PARSE --> TRIM
    end

    TRIM --> LOOP

    subgraph LOOP["2. Per-paper extraction agent (mcp_extraction/agent/extraction_agent.py, LangGraph)"]
        direction TB
        START2(["paper with full_text"]) --> NOFT{"full text<br/>present?"}
        NOFT -- "no" --> FAILFAST["FAILED: no_full_text<br/>(no LLM call)"]
        NOFT -- "yes" --> DECIDE["decide (LLM)<br/>pick next action from legal menu"]
        DECIDE --> ROUTE{"route_after_decide"}
        ROUTE -- "cancelled" --> ENDX(["FAILED: cancelled"])
        ROUTE -- "budget exhausted" --> FIN
        ROUTE -- "no decision / illegal" --> DECIDE
        ROUTE -- "extract / critique / repair / lookup" --> TOOL["tool_execute<br/>(agent_tools)"]
        ROUTE -- "review (once)" --> RR["review_repair<br/>repair from reviewer verdicts,<br/>keep only if verdicts improved,<br/>else restore snapshot"]
        RR --> DECIDE
        TOOL --> AUTO["auto-checks after extract/repair:<br/>drop _deleted, dedupe with null-fill merge,<br/>re-stamp record_ids"]
        AUTO --> DECIDE
        TOOL --> DECIDE
        DECIDE -- "finish" --> FIN["finalize<br/>quote check (mutation position / verbatim)<br/>quarantine bad records with reason<br/>accepted + quarantined"]
    end

    FIN --> PERSIST

    subgraph OUT["3. Output"]
        PERSIST["persist paper row<br/>(status, records, error)"]
        PERSIST --> DS["write accepted records<br/>to dataset (if dataset_name)"]
        DS --> RESULT["RunResult JSON<br/>per-paper status + records"]
    end
```

## Key guarantees along the way

- **Budgets in code, not prompts**: per-paper step budget (`AGENT_MAX_STEPS_PER_PAPER`), plus the decide-loop's invalid-action streak and repair-stall guards.
- **Hallucination floor**: finalize's quote check quarantines records whose first-field value can't be located in the source text.
- **Fail soft**: one paper failing never aborts the run; errors are recorded per paper.
