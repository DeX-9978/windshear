# Article processing flow

End-to-end path of one article through the pipeline (single extraction path: the LangGraph decide-loop agent, plus the optional Knowledge Agent).

```mermaid
flowchart TB
    subgraph INGEST["1. Ingestion (orchestrator.execute_run)"]
        direction TB
        Q["Query run<br/>POST /api/runs"] --> REF["Query reformulation<br/>(LLM, 3-6 variants)"]
        REF --> SEARCH["PubMed esearch + efetch<br/>(pool = N x multiplier)"]
        SEARCH --> RANK["LLM relevance ranking<br/>(one call, title+abstract)"]
        RANK --> FETCH["Full-text fetch chain<br/>NCBI efetch PMC -> Europe PMC<br/>-> Unpaywall -> PDF"]
        PDF["PDF run<br/>POST /api/runs/pdf"] --> PARSE["PyMuPDF text extraction<br/>(full_text set immediately)"]
        FETCH --> TRIM["Trim to N papers<br/>record failed fetches as FAILED"]
        PARSE --> TRIM
    end

    TRIM --> LOOP

    subgraph LOOP["2. Per-paper extraction agent (app/agent/extraction_agent.py, LangGraph)"]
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

    FIN --> KA_GATE

    subgraph KA["3. Knowledge Agent (app/knowledge_agent/, if KA_ENABLED and records exist)"]
        direction TB
        KA_GATE{"gaps detected?"}
        KA_GATE -- "no" --> KEEP["keep first-pass records"]
        KA_GATE -- "yes" --> ROUNDS["per-record rounds loop<br/>(max KA_MAX_ROUNDS, default 2)"]
        ROUNDS --> QB["question_builder -> planner -> navigator<br/>(tool loop: list_sections / search /<br/>read_section / get_table / read_span)<br/>-> reader -> verifier"]
        VER["verifier<br/>deterministic: quote exists in text,<br/>answer fits field schema<br/>LLM: evidence supports answer"] --> ROUTER["router<br/>answer / reformulate+search again / give up<br/>(budgets enforced in code)"]
        ROUTER -- "reformulate (budget left)" --> PL["planner"]
        PL --> NAV2["navigator -> reader -> verifier"]
        NAV2 --> ROUTER
        ROUTER -- "answer or not_found" --> FINAL["finalize question<br/>status: found / partial /<br/>not_found / conflicting"]
        FINAL --> MERGE["merge_results<br/>policy: fill_only / fill_and_correct / flag_only<br/>provenance on every patched field<br/>not_found leaves field, records checked<br/>conflicting flags for review"]
        MERGE --> ROUNDS
    end

    KEEP --> PERSIST
    MERGE --> PERSIST
    FIN -- "KA disabled" --> PERSIST

    subgraph OUT["4. Output"]
        PERSIST["persist paper row<br/>(status, records, error)"]
        PERSIST --> DS["write accepted records<br/>to dataset (if dataset_name)"]
        DS --> RESULT["RunResult JSON<br/>per-paper status + records<br/>+ KA provenance keys"]
    end
```

## Key guarantees along the way

- **Budgets in code, not prompts**: per-paper step budget (`AGENT_MAX_STEPS_PER_PAPER`), per-question step/reformulation budgets, per-paper KA rounds (`KA_MAX_ROUNDS`).
- **Hallucination floor**: finalize's quote check quarantines records whose first-field value can't be located in the source text.
- **`not_found` is first-class**: the Knowledge Agent may abstain; merge never silently overwrites a first-pass value, and `conflicting` flags rather than resolves.
- **Fail soft**: one paper or one question failing never aborts the run; errors are recorded per paper / per question.
