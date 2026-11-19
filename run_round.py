"""Driver for one extraction round: launch a run, poll to completion, save results.

Usage:
    python run_round.py --approach planA --input query
    python run_round.py --approach planA --input pdf
    python run_round.py --approach planB --input query
    python run_round.py --approach planB --input pdf

--approach is only a dataset-naming convention now (planA/planB); the server runs
the single LangGraph extraction agent regardless.
"""
GOAL = "GOAL: Extract only amino-acid substitutions that were characterized in this paper (mutations merely cited from other studies are out of scope) in Influenza viruses (all subtypes), with protein, host, phenotypic effect direction (neutral/negative amino acids), associated strains and years, interaction type, and a concise effect summary.\nINTENT: Build a structured dataset of Influenza mutations with phenotypic context (harmless vs harmful amino acid at each position) and strain provenance.\nRECORD: One record per (mutation and strain pair) instance in an Influenza virus, together with the biological context (protein, subtype, host, effect, strains) it was reported in.  When a mutation is reported for multiple strains, emit one record per pair, duplicating the mutation fields.\nSCOPE: Influenza viruses; All subtypes/serotypes; All viral proteins\nEVIDENCE STANDARD: Any evidence types in scope; reviews and computational/structural studies flagged as secondary evidence\nSCENARIOS (apply these rules):\n- Protein named only as a gene segment, non-standard alias, or implied by context (e.g. 'segment 4', 'hemagglutinin') -> accept the record (Map to canonical short form (HA, NA, M1, M2, NS1, NS2, NP, PA, PB1, PB2); do not leave Protein null.)\n- Mutation string required non-trivial normalization (spacing, arrows, table formatting) so it does not appear verbatim in text -> keep but flag as lower confidence (Keep the normalized record but flag it, since exact-text verification cannot confirm it.)\n- Mutation occurs in a protein outside the allowed list (e.g. PB1-F2, uncanonicalized ORF) -> keep but flag as lower confidence (Keep with closest canonical protein if applicable; otherwise flag for review.)\n- Mutation reported but no neutral/negative amino-acid pair or strain metadata given -> accept the record, leaving unstated fields null (Keep the record; leave Neutral_AA, Negative_AA and strain fields null rather than guessing.)\n- Mutation with multiple reported strains, select the most relevant strain in context to its mutation.\n- Paper is a review citing other studies' mutations -> keep but flag as lower confidence (Secondary evidence; flag it.)\n- Paper is about a different virus or has no protein-level data -> reject / do not create a record (Skip; do not fabricate records.)"

FIELDS = [{'name': 'mutation', 'description': 'Amino-acid substitution as [RefAA][Position][MutAA], e.g. E327G. No protein or gene prefix. Must match regex ^[A-Z]\\d+[A-Z]$.'}, {'name': 'protein', 'description': 'Viral protein carrying the mutation. Must be exactly one of: HA, NA, M1, M2, NS1, NS2, NP, PA, PB1, PB2.'}, {'name': 'Subtype', 'description': 'Virus subtype or serotype exactly as reported in the article, e.g. H3N2, H9N2, B/Victoria.'}, {'name': 'Host', 'description': "Natural host of the virus isolate in which the mutation was observed, selected, or experimentally tested, e.g. Human, Avian, Swine, Equine, Canine. Do not use laboratory cell lines or animal models. Multiple hosts must be separated with '/'."}, {'name': 'Neutral_AA', 'description': 'Single-letter amino acid corresponding to a neutral phenotypic effect according to the article. Must match regex ^[A-Z]$.'}, {'name': 'Negative_AA', 'description': 'Single-letter amino acid corresponding to a negative phenotypic effect according to the article. Must match regex ^[A-Z]$.'}, {'name': 'Effects', 'description': 'Effects explicitly stated or clearly demonstrated in the article. Must be exactly one of: Antigenic Drift, Virulence, Host Specificity Shift, Mild Drug Resistance, Strong Drug Resistance, Other.'}, {'name': 'Interaction', 'description': 'Type of interaction involving the mutation studied or described in the article. Must be exactly one of: none, antibody, hostProtein, drug, nucleic_acids, other.'}, {'name': 'Comments', 'description': 'One or two concise sentences summarizing the effects of the specific mutation.'}, {'name': 'strain_neutral', 'description': 'Name of the strain carrying the wildtype (neutral) amino acid of the mutation, exactly as written in the article, e.g. A/Puerto Rico/8/1934.'}, {'name': 'strain_mutant', 'description': 'Name of the strain explicitly stated in the article as carrying the mutant amino acid at the relevant position, exactly as written in the article, e.g. A/duck/Hong Kong/301/1978.'}, {'name': 'strain_neutral_year', 'description': 'Year in which the reference strain carrying the neutral amino acid was collected. Digits only.'}, {'name': 'strain_mutant_year', 'description': 'Year in which the mutant strain was collected. Digits only.'}, {'name': 'Evidence', 'description': 'Verbatim sentence copied exactly from the paper supporting this record. Never paraphrase.'}]

IDENTITY_FIELDS = ['mutation', 'protein', 'Subtype', 'strain_mutant']


import argparse
import json
import sys
import time
from pathlib import Path

import requests

BASE = "http://127.0.0.1:8765"
ROOT = Path(__file__).resolve().parent
PDF_PATH = ROOT / "test-article-18625765.pdf"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def build_context() -> dict:
    return {
        "goal": GOAL,
        "fields": FIELDS,
        "multi_record": True,
        "identity_fields": IDENTITY_FIELDS,
    }


def ensure_dataset(name: str) -> None:
    r = requests.post(f"{BASE}/api/datasets", json={"name": name, "fields": FIELDS}, timeout=30)
    if r.status_code in (200, 201):
        print(f"dataset {name}: created")
    elif r.status_code == 409:
        print(f"dataset {name}: already exists")
    else:
        print(f"dataset {name}: HTTP {r.status_code} {r.text[:200]}")


def launch_query_run(dataset: str, alignment_template: dict | None = None,
                     alignment_enabled: bool | None = None) -> str:
    payload = {
        "query": "18625765",
        "context": build_context(),
        "dataset_name": dataset,
        "log_prompts": True,
    }
    if alignment_template is not None:
        payload["alignment_template"] = alignment_template
    if alignment_enabled is not None:
        payload["alignment_enabled"] = alignment_enabled
    r = requests.post(f"{BASE}/api/runs", json=payload, timeout=60)
    r.raise_for_status()
    return r.json()["run_id"]


def launch_pdf_run(dataset: str, alignment_template: dict | None = None,
                   alignment_enabled: bool | None = None) -> str:
    ctx = json.dumps(build_context())
    data = {"context": ctx, "dataset_name": dataset, "log_prompts": "true"}
    if alignment_template is not None:
        data["alignment_template"] = json.dumps(alignment_template)
    if alignment_enabled is not None:
        data["alignment_enabled"] = "true" if alignment_enabled else "false"
    with open(PDF_PATH, "rb") as fh:
        r = requests.post(
            f"{BASE}/api/runs/pdf",
            files={"files": (PDF_PATH.name, fh, "application/pdf")},
            data=data,
            timeout=120,
        )
    r.raise_for_status()
    return r.json()["run_id"]


TERMINAL = {"completed", "partial", "failed", "cancelled"}


def poll_run(run_id: str, timeout_s: int = 3600) -> dict:
    deadline = time.time() + timeout_s
    last_status = None
    while time.time() < deadline:
        r = requests.get(f"{BASE}/api/runs/{run_id}", timeout=30)
        r.raise_for_status()
        state = r.json()
        status = state.get("status")
        if status != last_status:
            print(f"  [{time.strftime('%H:%M:%S')}] status={status} "
                  f"llm_calls={state.get('llm_calls')} llm_tokens={state.get('llm_tokens')}", flush=True)
            last_status = status
        if status in TERMINAL:
            return state
        time.sleep(10)
    raise TimeoutError(f"run {run_id} did not finish within {timeout_s}s")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--approach", required=True, choices=["planA", "planB"])
    ap.add_argument("--input", required=True, choices=["query", "pdf"])
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--alignment-template", type=Path, default=None,
                    help="path to an alignment template JSON file; enables sequence alignment")
    ap.add_argument("--no-alignment", action="store_true",
                    help="force sequence alignment off even if the dataset has a saved template")
    args = ap.parse_args()

    dataset = f"{args.approach.lower()}_{args.input}"
    ensure_dataset(dataset)

    alignment_template = None
    alignment_enabled = None
    if args.alignment_template:
        alignment_template = json.loads(args.alignment_template.read_text(encoding="utf-8"))
        alignment_enabled = True
    elif args.no_alignment:
        alignment_enabled = False

    print(f"launching {args.approach} {args.input} round {args.round} (dataset={dataset})", flush=True)
    if args.input == "query":
        run_id = launch_query_run(dataset, alignment_template, alignment_enabled)
    else:
        run_id = launch_pdf_run(dataset, alignment_template, alignment_enabled)
    print(f"run_id={run_id}", flush=True)

    state = poll_run(run_id, timeout_s=args.timeout)

    out_path = RESULTS_DIR / f"{args.approach}_{args.input}_r{args.round}.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, default=str)
    print(f"saved {out_path}", flush=True)

    papers = state.get("papers") or []
    n_records = sum(len(p.get("records") or []) for p in papers)
    print(f"final status={state.get('status')} papers={len(papers)} records={n_records} "
          f"llm_calls={state.get('llm_calls')} llm_tokens={state.get('llm_tokens')}", flush=True)
    alignment = state.get("alignment")
    if alignment:
        print(f"alignment: enabled={alignment.get('enabled')} status={alignment.get('status')} "
              f"mapped={alignment.get('mapped')}/{alignment.get('total')} "
              f"json={alignment.get('json_path')}", flush=True)
    return 0 if state.get("status") in ("completed", "partial") else 1


if __name__ == "__main__":
    sys.exit(main())
