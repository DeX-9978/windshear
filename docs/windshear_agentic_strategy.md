# Windshear: Proposed Agentic Extraction Strategy

Status: **design proposal, for discussion (no implementation yet)**
Builds on: *Windshear Strategy & Prompt Improvement Plan* (PDF run `b0efc2f27709` vs query run `83d12cc67f3e`)

---

## 1. Goal

Extract complete, correct, evidence-backed records from scientific papers, with an **agentic loop where the LLM decides the next tool**, while code guarantees the loop cannot thrash, stall, or lose good data.

Extraction quality is the success criterion. Every design choice below is judged by whether it improves recall (no missed instances), precision (no wrong values), or recoverability (bad records do not block good ones).

---

## 2. What went wrong in the observed runs

| # | Failure class | Observed symptom |
|---|---|---|
| 1 | Fix deadlock | `targeted_fix` can only set values; 13 consecutive failed fixes (~159K tokens, 14/20 steps) |
| 2 | Context loss between agents | Critique, decide and fix communicate via lossy prose summaries; agent re-applied a value the critique said to remove |
| 3 | Prompt gaps | No strain-pair convention, no "clear a field" semantics, batch-level reviewer verdicts |
| 4 | Source quality | PDF OCR artifacts (ligatures, lost glyphs, run-together tables) fed extraction errors |

---

## 3. Current flow (as wired today)

```mermaid
flowchart TD
    S(["START"]) --> G["guard<br/>hard rules, budget, stalls"]
    G -->|"blocked / no budget"| FS["force_stop"] --> E(["END"])
    G --> D["decide (LLM)<br/>one action, lossy state summary"]
    D -->|"fetch"| TF["fetch"]
    D -->|"extract"| TE["extract<br/>key = first field"]
    D -->|"critique"| TC["critique<br/>prose issues"]
    D -->|"targeted_fix"| TX["targeted_fix<br/>set-value only"]
    D -->|"accept"| AG["accept_gate"]
    D -->|"reject_paper"| FS
    TF -->|"ok"| G
    TF -->|"fail"| FS
    TE --> G
    TC --> G
    TX --> G
    AG -->|"below min confidence"| D
    AG -->|"pass"| A["accept (one-shot)<br/>verify, normalize, review, stamp"]
    A --> E
```

Weak points: `decide` is blind to fix outcomes; critique issues are not machine-actionable; `targeted_fix` cannot clear or delete; reviewer verdicts are stamped but never acted on; accept is one-shot.

---

## 4. Design principles

1. **The LLM decides, code constrains.** The LLM picks the next tool. Code decides which tools are *legal* right now and what the LLM gets to see.
2. **Show causality.** The agent always sees: last action, its outcome, and the issue it was meant to address.
3. **Deterministic work stays deterministic.** Quote verification, dedupe, and schema checks are code, run automatically after every tool, and never cost an agent decision.
4. **Stable identity.** Records have stable IDs (not list positions), so deletions never shift references.
5. **Evidence over assertion.** Every extracted value carries a verbatim quote that can be checked against the source text.
6. **Partial success.** Clean records ship; doubtful ones are quarantined. One bad record never blocks the rest.
7. **Everything is bounded.** Steps, tokens, consecutive failures, and repair rounds are config-driven; worst case degrades gracefully, never loops forever.
8. **Domain-agnostic engine.** Domain knowledge lives only in the dataset definition and domain-pack YAML.

---

## 5. Proposed flow (agentic hub with guarded tools)

```mermaid
flowchart TD
    S(["START"]) --> P["prepare source<br/>PDF cleanup, table-aware chunks"]
    P --> G["guard<br/>builds state + legal action menu<br/>budgets, failure counts, last result"]
    G --> D["decide (LLM)<br/>picks ONE legal action"]

    D -->|"extract"| X["extract<br/>recall + fill, evidence quote per value"]
    D -->|"lookup"| L["lookup<br/>search source, read a table"]
    D -->|"critique"| C["critique<br/>structured issues by record id"]
    D -->|"repair"| R["repair<br/>batch set / clear / delete"]
    D -->|"review"| V["review<br/>independent per-record verdicts"]
    D -->|"finish"| F["finalize<br/>accept clean, quarantine flagged"]

    X --> AC
    L --> AC
    C --> AC
    R --> AC
    V --> AC
    AC["auto-checks (code)<br/>quote in source, dedupe, record outcome"] --> G

    F --> E(["END"])
```

Loop: **guard → decide → tool → auto-checks → guard**, until the agent chooses `finish` or the guard forces it.

---

## 6. Components

### 6.1 prepare source (code)
- PDF-only text cleanup: ligature normalization, de-hyphenation, conservative `±` restoration (number-space-number only), repeated header/footer removal, `_pdf_cleaned` marker.
- Table-aware chunking: tables are kept as their own chunks so values stated only in a table are not lost.
- No PDF-to-PMC source upgrading (confirmed scope decision).

### 6.2 guard (code)
Runs before every decision. Produces:
- **Structured state**: record count, per-record issue counts, last action and its outcome, open issues, confidence, budget left.
- **Legal action menu**: actions not allowed right now are removed, not merely discouraged.
  - `repair` removed after N consecutive failed repairs (`AGENT_MAX_CONSECUTIVE_FIX_FAILURES`, default 3).
  - `finish` forced when the step or token budget is exhausted.
  - `extract` re-run is scoped (failing chunks or records) when no progress is detected.
- **Progress tracking**: if the open-issue count has not dropped across rounds, steer toward scoped re-extract, then finish with quarantine.
- **Fallback**: if `decide` returns an invalid or repeated action, code substitutes a safe default (usually `critique`, or `finish` when out of budget).

### 6.3 decide (LLM)
- Sees the structured state and only the legal actions.
- Hard rules in prompt: wrong or removable value means `repair` (clear or delete), not full re-extract; never invent values, null is acceptable.
- Open-ended by design: new tools can be added to the menu without rewiring the graph.

### 6.4 Tools

| Tool | Type | Purpose |
|---|---|---|
| `extract` | LLM | **Recall pass** lists every instance with its identity key; **fill pass** fills fields per instance with a verbatim evidence quote. Rolling extraction reports a compact table of known keys and null fields so later chunks complete earlier records. |
| `lookup` | code | `search_source(query)`, `get_table(n)`, `verify_quote(record, field)`. Lets the agent check the paper instead of re-extracting. |
| `critique` | LLM | Returns **structured issues**: `record_id`, `field`, `op` (set / clear / delete_record / note), `evidence`. Prose fallback tolerated for small models and parsed with the `[set]/[clear]/[delete_record]/[note]` prefix convention. |
| `repair` | mixed | Applies all open issues in **one step**. `clear` and `delete_record` are direct edits (no LLM). `set` uses a targeted LLM call with the relevant source snippet and may return null if the text states no value. Every operation is reported back as a result entry. |
| `review` | LLM | Independent, fresh-context reviewer. Per-record verdicts: `accept / flag / reject` with notes. Batch-level verdict only as fallback for single-record mode. |

### 6.5 auto-checks (code, after every tool)
- Verify each evidence quote exists in the source; clear or flag values whose quote is missing.
- Dedupe by composite identity key.
- Basic schema and format validation.
- Write `last_action_result` for the guard.

### 6.6 finalize (code)
- Normalize accepted records.
- Partition: **accepted** vs **quarantined (`needs_review`)**, with reasons.
- Emit a quality report (counts, open issues, budget used).
- Flagged records get at most `AGENT_MAX_REPAIR_ROUNDS` (default 1) repair rounds before quarantine.

---

## 7. Data contracts

**Record identity**
- Stable `record_id` per instance; positions are display-only.
- Composite identity key from `identity_fields` on the dataset definition (virology example: mutation + strain). `delete_record` and issues reference `record_id`, so deletions never shift other references.

**Value with evidence**
- `{value, quote, source_chunk}`; null is always valid.

**Issue**
- `{record_id, field, op, evidence}` where `op` is `set | clear | delete_record | note`.

**Fix/action result**
- `{record_id, field, mode, outcome: applied | no_value | stalled | invalid_field | invalid_record, value}` plus the issue it addressed.

---

## 8. Extraction-quality measures

1. **Two-pass extraction** separates recall (find every instance) from precision (fill fields), so misses are measurable.
2. **One record per distinct instance**: same mutation in different strains or conditions is a separate record.
3. **Table and footnote values count**; if narrative and table disagree, extract the table value and note the conflict in the most suitable field, or leave the conflicting field null.
4. **Never invent a value.** Null is always acceptable.
5. **Evidence grounding** catches unsupported values automatically (for example `Host=Avian` when the virus is human).
6. **Independent per-record review** replaces batch-level verdicts.
7. **Domain pack** (`virology.yaml`): strain naming rules; distinguish clinical isolates from engineered or lab-selected mutants (parent strain is the wild-type side of a pair). New optional `extraction_rules` key injected into extract and critique prompts by trigger detection; new domains need only a YAML file.

---

## 9. Configuration

| Setting | Default | Meaning |
|---|---|---|
| `AGENT_MAX_STEPS_PER_PAPER` | existing | Hard step budget |
| `AGENT_MAX_CONSECUTIVE_FIX_FAILURES` | 3 | Removes `repair` from the menu after N failures in a row |
| `AGENT_MAX_REPAIR_ROUNDS` | 1 | Repair rounds allowed for reviewer-flagged records |
| Token budget | to decide | Per-paper cap |

---

## 10. What carries over from the original plan, and what changes

**Kept:** fix modes (set / clear / delete_record), circuit breaker, fix-result feedback, composite identity keys, strain-pair prompt rules, per-record reviewer verdicts, PDF text cleanup, domain-pack `extraction_rules`, config-driven bounds.

**Changed:**
- Issues become structured objects (prefix parsing is the fallback, not the primary contract).
- `record_id` replaces `record_index` (avoids index shift after deletions).
- One batched `repair` replaces one-fix-per-step.
- The accept gate and review-driven repair loop are replaced by the guard, which keeps the agent loop going until `finish`.
- Failing tools are removed from the menu by code, not banned by prompt text.
- Evidence quotes plus automatic verification are new.
- Recall and fill passes are separate.
- Partial acceptance with quarantine replaces all-or-nothing accept.
- Progress-based stopping supplements step counts.
- New `lookup` tool lets the agent verify against the paper.

**Inconsistency to resolve in the original plan:** B1 says the `identity_fields` default is the first two fields; the trade-offs section says first field only with datasets opting in.

---

## 11. Open decisions

1. **Budgets:** step and token limits per paper.
2. **Invalid action fallback:** confirm safe default (`critique`, or `finish` when out of budget).
3. **Identity key default:** first field only, or first two fields.
4. **Quarantine policy:** ship flagged records with a `needs_review` label, or withhold them.
5. **Evidence quotes:** accept the extra output-token cost per value.

---

## 12. Validation plan

1. Unit tests: composite dedupe, repair modes, guard menu filtering and circuit breaker, structured issue parsing, evidence verification, PDF cleanup, bounds on repair rounds.
2. Re-run both original extractions (PDF upload and query `18625765`); expect no `fix/no_value` thrash, per-record verdicts, and no merged strain pairs.
3. Targeted checks:
   - H274Y pairs A/Texas/36/91 (parent) with the mutant.
   - D151A emits both A/Oman/6943/2005 and A/Canada/270/2007.
   - B/Michigan/20/2005 H274Y appears (both runs missed it).
4. **Gold set**: a small labeled set with field-level precision and recall, so before/after comparisons are measurable.
5. Generalization smoke test with a second domain or a synthetic dataset using different `identity_fields`.

---

## 13. Simple explanation

A small team works on one paper at a time:

- **Decide** is the manager. It is the only part that thinks about what to do next.
- **Guard** is the assistant. It writes a clear status note before every decision and hides jobs that keep failing.
- **Tools** are the workers: extract, lookup, critique, repair, review.
- **Auto-checks** are the inspector. Code verifies that every quote is really in the paper, removes duplicates, and logs the result.
- **Finalize** ships the clean records and sets doubtful ones aside with a label.

The loop is: guard gives status and menu, manager picks a job, a worker does it, the inspector checks it, back to the guard. The LLM is in charge of what happens next; code only keeps it honest and informed.
