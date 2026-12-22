# Comparative Report: Approach A (plan.md) vs Approach B (Agentic Hub-and-Spoke)

**Paper:** Sheu et al. 2008, *J. Infect. Dis.* — oseltamivir/zanamivir NA-inhibitor surveillance (PMID 18625765)
**Inputs:** query run (PubMed ID `18625765`) and PDF run (`test-article-18625765.pdf`)
**Budget:** 3 complete extraction rounds max per combo; **rounds used: 2 of 3 per combo** (round 3 intentionally reserved/unused)
**Model:** `glm-5-3-flash`, reasoning effort `low`. No commits or pushes were made.

---

## 1. The two implementations

### Approach A — "plan.md" (single-agent loop with verify/repair, `graph.py` + `prompts.py`)
- One decide→extract→critique→targeted_fix loop per paper, budget 20 agent steps.
- Hard breaker on 3 consecutive fix failures; accept-gate max 2 blocks.
- `verify_records` drops anti-hallucination failures; reviewer runs in batches of 10.
- `force_stop` (budget exhausted) keeps **raw best-effort records** — unverified, unreviewed, no stamps.

### Approach B — "windshear_agentic_strategy.md" (hub-and-spoke agentic, `agentic_graph.py` + `agentic_tools.py`)
- Hub LLM chooses legal actions (`agentic_extract` per 15k-char chunk, `agentic_critique`, `agentic_repair`, `agentic_review`).
- Forced critique after 2 invalid decisions; `_quote_check` stamps → `_finalize` quarantines.
- **One** review call for ALL records (truncation risk at high record counts).
- Chunked extraction (4 chunks PDF, 5 chunks query) with identity dedupe on (mutation, protein, Subtype, strain_mutant).

### Shared fixes made before/during testing (code-review + no-LLM dry run, 8/8 checks, 77/77 unit tests)
1. **planB JSON-Lines parser** (`parsers.parse_json_objects`) — round-1 extract responses were being dropped wholesale.
2. **planA hard breaker** in `tool_targeted_fix` — stops infinite fix thrash.
3. **planA valid-field line** in `decide_user` — instructs the LLM to only fix real schema fields.
4. **critique.py crash fix** — planA pdf round-2 first attempt crashed (`AttributeError` in `review_records`) when the reviewer returned no JSON; now unparseable batches are flagged-and-continued, and an empty verdicts array means all-accept. 4 unit tests added.

---

## 2. Round-by-round results

| Run | Round | Status | Records | LLM calls | Tokens | Duration |
|---|---|---|---|---|---|---|
| planA pdf | 1 | completed | 15 | 28 | 299,401 | 243s |
| planA pdf | 2 | **force_stopped** (budget) | 20 | 38 | 536,868 | 130s |
| planA query | 1 | completed | 22 | 42 | 669,831 | 705s |
| planA query | 2 | **force_stopped** (budget) | 32 | 38 | 599,797 | 111s |
| planB pdf | 1 | completed | 4 | 28 | 294,150 | 216s |
| planB pdf | 2 | accepted | **62** | 12 | 209,385 | 152s |
| planB query | 1 | completed | 4 | 13 | 126,794 | 143s |
| planB query | 2 | accepted | **49** | 13 | 224,399 | 152s |

**Dataset rows written** (`_write_dataset` only takes ACCEPTED papers): `ds_plana_pdf`=15, `ds_plana_query`=22 (round-1 rows; round-2 force_stopped papers wrote **0 rows**), `ds_planb_pdf`=65, `ds_planb_query`=52.

**Key structural finding:** planA never finished a round-2 paper within its 20-step budget — both round-2 runs ended `force_stopped`, so their records bypassed verification and review entirely and never reached the dataset. planB completed both round-2 runs with fewer calls and fewer tokens.

---

## 3. Mutation precision / recall (gold set = 30 characterized mutations)

Gold set corrected during scoring: **D79G is real** (Table 3 lists "D79G, S247G" for A/Guangdongluohu/1232/2006) — it was initially mis-scored as a hallucination.

| Run | Unique mutations | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|---|
| planA pdf r2 | 12 | 12 | **0** | 18 | **1.00** | 0.40 |
| planA query r2 | 18 | 18 | **0** | 12 | **1.00** | 0.60 |
| planB pdf r2 | 30 | 30 | **0** | **0** | **1.00** | **1.00** |
| planB query r2 | 28 | 28 | **0** | 2 | **1.00** | 0.93 |

- **Zero false positives in all four runs** — no fabricated mutations anywhere.
- planB pdf achieved **perfect recall**: all 30 mutations, including the hard ones (S247N, S274G, A27S, S31N, T325I, V165I, L338S, V313A, R371K, S315G, D251G, I222T).
- planA's recall ceiling is structural: the decide→extract loop spends its 20-step budget on fix thrash and never extracts the full mutation inventory (18 FNs in pdf, 12 in query).
- planB query missed S247N/S274G — the query text contains them only in one aggregate sentence ("contained the change S247N or S274G"); the PDF run's table formatting made them easier to attribute. planB pdf captured both.

---

## 4. Field extraction quality

### Fill rates (round 2)

| Field | planA pdf (20) | planA query (32) | planB pdf (62) | planB query (49) |
|---|---|---|---|---|
| mutation / protein / Subtype / Host / Effects / Interaction / Comments / Evidence | 20/20 | 32/32 | 62/62 | 49/49 |
| Neutral_AA / Negative_AA | 20/20 | 32/32 | 62/62 | **30/49** |
| strain_neutral | 10/20 | 32/32 | 14/62 | 14/49 |
| strain_mutant | 20/20 | 32/32 | 52/62 | 46/49 |
| strain_neutral_year | 10/20 | 32/32 | 14/62 | 14/49 |
| strain_mutant_year | **19/20** | 31/32 | 52/62 | 39/49 |

### Interpretation
- **planA fills more strain fields per record but on far fewer records** — and its fills are partly *inventions of convention*: e.g. `strain_mutant = "A/turkey/Minnesota/833/80 R292K mutant"` (a derived label, not paper text) and `strain_neutral = strain_mutant` for engineered mutants. planB leaves such fields null and keeps the parent strain in both slots (`A/turkey/Minnesota/833/80 -> A/turkey/Minnesota/833/80`), which is cleaner for identity/dedup.
- **planB query's 19 null Neutral_AA/Negative_AA records are a real gap**: the neutral AA is trivially derivable from the mutation string itself (D151V → Neutral_AA=D). The agentic extract prompt doesn't instruct derivation from the mutation notation.
- **planA pdf record 19 lost its `strain_mutant_year` key entirely** after 8 targeted_fix attempts on the same record — fix thrash didn't just fail to repair, it *destroyed* a previously filled field.
- **planB pdf's 10 null strain_mutant records are legitimate** per GOAL scenario 4 (surveillance/outlier statements where no isolate is named: "one A(H3N2) surveillance outlier", "three oseltamivir mild outliers", influenza B outliers, the 2007-2008 season aggregate).

### Enum compliance
- **Subtype spelling is planB's biggest consistency failure**: planB pdf mixes `A(H3N2)`=23, `H3N2`=9, `A(H1N1)`=11, `H1N1`=6, `B`=9, `H4N2`=4. planA is perfectly consistent (`H1N1`/`H3N2`/`H4N2`/`B`) because a single extraction pass sets the convention. planB's per-chunk extraction lets each chunk pick its own spelling, and the identity dedupe keys on Subtype, so `"H3N2"` vs `"A(H3N2)"` **defeats deduplication** (see §5).
- Effects: planA strictly Mild/Strong; planB adds 2 `Other` (novel B/H3N2 outlier mutations with unknown clinical relevance — defensible, arguably more honest).
- Host/Interaction/protein: consistent in all runs. planB pdf's single M2/S31N record is correct (adamantane resistance in M2 mentioned in the paper).

---

## 5. Duplicates and chunk-boundary artifacts

### planB pdf r2: 5 chunk-boundary duplicate pairs (chunk 1 vs chunk 2)
| Mutation | Strain | Copies | Why it survived |
|---|---|---|---|
| E119V | A/Washington/1/2007 → A/Texas/12/2007 | r14 / r38 | Subtype `H3N2` vs `A(H3N2)` |
| D151A | → A/Oman/6943/2005 | r15 / r42 | Subtype spelling |
| D151A | → A/Canada/270/2007 | r16 / r41 | Subtype spelling |
| H274N | → A/Canada/83/2006 | r18 / r44 | Subtype spelling |
| H126N | → A/Hubei/Jiangan/1251/2006 | r23 / r35 | Subtype spelling |

All 5 second copies (r35, r38, r41, r42, r44) are in the **unstamped** set — the reviewer never saw them (§6), so no dedupe/flag pass ran on them. The H274Y r5 (influenza B) vs r62 (H1N1 2007-2008) pair is **not** a duplicate — genuinely different facts, correctly kept.

### planB query r2: reviewer caught 1 real duplicate
r49 E119V flagged as "Duplicate of r44" + Effects inconsistency → quarantined. This is the agentic review working as designed — but it only works when the reviewer sees the records.

### planA
No duplicate groups in either run (single-pass extraction + identity dedupe on normalized Subtype).

---

## 6. The planB review truncation finding (most important reliability issue)

planB pdf r2's single `agentic_review` call covered **62 records** with `max_tokens=4000`. The response was truncated mid-object at record r33 (raw length 4040). Consequences:

- Only **33/62** records received `_reviewer_verdict` stamps (all accept).
- **29 records (r34–r62) were silently treated as accepted** — `agentic_review` only stamps records present in the verdicts array, and unstamped records pass through `_finalize` unquarantined.
- The 5 chunk-boundary duplicates above all live in the unstamped set and were never flagged.
- planB query r2 (49 records, response len 7521) completed — 48 accept + 1 flag — so the failure mode is **load-dependent and silent**: no error, no warning, just missing oversight.

**Fixes needed (not applied — would require a round-3 run to validate):** paginate review into batches of ~25–30 records, or raise `max_tokens` for the review call, and treat "records not covered by verdicts" as flagged-for-review rather than silently accepted.

---

## 7. Agent-behavior analysis

### planA: fix thrash dominates the budget
planA pdf r2 step sequence: extract → critique → **9 targeted_fix** (including two invented fields `missing_T325I` and `missing_A27S` despite the valid-field prompt line) → **full re-extract at step 12** (destroying all prior repairs) → critique → **7 more targeted_fix on record 19 alone** (strain_neutral/strain_mutant/Comments/year/Evidence thrash) → budget exhausted. planA query r2 is similar: 11 targeted_fix mostly on record 31, plus a mid-loop re-extract.

- The decide/extract/critique loop **cannot add new records** — the LLM tried twice to add T325I/A27S via bogus `missing_*` fields, and both attempts failed. planA's action space has no "add record" verb, so recall is capped at whatever the first extract produced.
- The re-extract action is destructive: it wipes repaired records and restarts the fix cycle, guaranteeing budget exhaustion.

### planB: efficient, but review is the bottleneck
planB pdf r2: 5 decide + 4 extract (one per chunk) + 1 critique + 1 repair + 1 review = 12 calls, 209k tokens, 152s, and a complete extraction. The hub-and-spoke loop spent its budget on *coverage* (4 chunks) instead of *repair thrash*. Its failure mode is concentrated in one place: the single review call.

---

## 8. Hallucination / invalid-field audit

- **Fabricated mutations: 0 across all 4 runs.**
- **Fabricated strains: 0** — all 16 spot-checked strain names (A/Canada/270/2007, A/Oman/6943/2005, A/Hubei/Jiangan/1251/2006, A/Gansu/Chenguan/1129/2007, A/Minnesota/23/2007, A/Texas/36/91, A/Brazil/80/2007, A/Montana/8/2007, A/Argentina/135/2005, A/Georgia/20/2006, A/Massachusetts/5/2007, A/Zhejiang/Xiangshan522/2006, A/Thailand/708/2006, A/Thailand/674/2006, A/Zhejiang/Xiaocheng/1345/2006, A/Guangdongluohu/1232/2006) appear verbatim in the source text.
- **Invalid fields:** planA pdf r2 had 2 attempted bogus fields (`missing_T325I`, `missing_A27S`) in tool args — both rejected by the engine, no dataset impact. planA pdf record 19 is missing the `strain_mutant_year` key entirely (schema violation caused by fix thrash).
- **Semantic conflations:** planB pdf r1 conflates the A/Texas/36/91 engineered-mutant fact with the six-surveillance-outliers fact in one record (Comments mention both; strains point to the mutant). planA keeps these as separate, cleanly-attributed records.
- **Derived labels:** planA's `"A/turkey/Minnesota/833/80 R292K mutant"` strain values are constructed, not quoted — a mild hallucination-by-convention that would break exact-match joins.

---

## 9. Verdict

| Dimension | Winner | Notes |
|---|---|---|
| Mutation recall | **planB** (1.00 pdf / 0.93 query vs 0.40 / 0.60) | planA's action space can't add records; budget dies in fix thrash |
| Mutation precision | Tie (1.00 both) | Zero FPs everywhere |
| Field completeness | planA per-record, **planB overall** | planA fills strains aggressively (sometimes over-fills); planB leaves legitimate nulls but misses derivable Neutral_AA in query run |
| Enum consistency | **planA** | planB's per-chunk Subtype spelling variance breaks dedupe |
| Duplicates | **planA** | planB pdf has 5 chunk-boundary dup pairs, unreviewed due to truncation |
| Completion reliability | **planB** | planA force_stopped both round-2 runs; records never reached dataset |
| Oversight integrity | **planA** (by default) | planB's silent-accept-on-truncation is the single worst reliability finding |
| Cost efficiency | **planB** | 12–13 calls / ~210–225k tokens vs 38 calls / ~540–600k tokens |

**Bottom line:** Approach B's agentic strategy extracts substantially more of the paper (perfect recall on the PDF run) at half the cost, and its review pass demonstrably catches real duplicates and Effects inconsistencies when it can see the records. But it ships two defects that must be fixed before production: (1) the single-call review truncates at ~60 records and **silently accepts** everything it didn't see, and (2) per-chunk extraction produces inconsistent Subtype spellings that defeat identity dedupe. Approach A is more consistent per record but structurally cannot achieve high recall: its loop has no add-record action, its re-extract is destructive, and its 20-step budget is consumed by repair thrash — both round-2 runs ended force_stopped with unverified records that never reached the dataset.

### Recommended next steps (round 3 candidates, not run)
1. planB: paginate `agentic_review` (batches of ~25) + flag unstamped records instead of silent accept; normalize Subtype at finalize (`A(H3N2)` → `H3N2`) before dedupe.
2. planB: derive Neutral_AA/Negative_AA from the mutation string when the text doesn't restate them.
3. planA: add an `add_record` targeted-fix verb, make re-extract non-destructive (merge instead of replace), and raise the step budget — or accept that the single-agent loop is the wrong shape for this task.
