"""Evaluation harness for the Knowledge Agent.

Runs the agent over a gold set (papers + known field values) and reports:
- fill rate: fraction of gold gaps the agent filled with an answer
- precision: fraction of filled values that match gold truth
- correct-abstention rate: says not_found when truth is absent from the paper
- average steps and token usage per question

Also supports --baseline: a single long-context call with the whole paper for
comparison.

Usage:
    python -m app.knowledge_agent.eval --gold gold.json --out report.json [--baseline]

Gold set format (JSON):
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
      "gold": {"host_species": "human"}          // null => truth absent from paper
    }
  ]
}
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.knowledge_agent.config import KnowledgeAgentConfig  # noqa: E402
from app.knowledge_agent.contracts import EntityContext, FieldDef, Gap, GapReason  # noqa: E402
from app.knowledge_agent.document import FlatTextDocument  # noqa: E402
from app.knowledge_agent.graph import run_knowledge_agent  # noqa: E402
from app.knowledge_agent.merge import merge_results  # noqa: E402
from app.logging_setup import get_logger  # noqa: E402

logger = get_logger("knowledge_agent.eval")


def load_gold_set(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().lower() == b.strip().lower()
    return a == b


def evaluate_paper(
    paper_spec: dict[str, Any],
    client: Any,
    config: KnowledgeAgentConfig,
) -> dict[str, Any]:
    document = FlatTextDocument(
        paper_id_value=paper_spec["paper_id"],
        title_value=paper_spec.get("title", ""),
        text=paper_spec["text"],
    )
    field_schemas = {
        f["name"]: FieldDef(
            name=f["name"],
            description=f.get("description", ""),
            type=f.get("type", "string"),
            allowed_values=f.get("allowed_values", []),
        )
        for f in paper_spec.get("fields", [])
    }
    gaps = [
        Gap(
            field_path=g["field_path"],
            reason=GapReason(g.get("reason", "missing")),
            current_value=g.get("current_value"),
            entity_context=EntityContext.model_validate(g.get("entity_context") or {}),
        )
        for g in paper_spec.get("gaps", [])
    ]
    record = paper_spec.get("record") or {
        g["field_path"]: g.get("current_value") for g in gaps
    }

    started = time.monotonic()
    results, meta = run_knowledge_agent(
        document=document,
        record=record,
        gaps=gaps,
        field_schemas=field_schemas,
        client=client,
        config=config,
        run_id=f"eval-{paper_spec['paper_id']}",
    )
    duration_ms = int((time.monotonic() - started) * 1000)

    gold = paper_spec.get("gold", {})
    per_question: list[dict[str, Any]] = []
    filled = 0
    correct = 0
    abstained_correct = 0
    truth_absent = 0
    steps_total = 0

    for result in results:
        truth = gold.get(result.field_path)
        absent = truth is None
        entry: dict[str, Any] = {
            "question_id": result.question_id,
            "field_path": result.field_path,
            "status": result.status,
            "answer": result.answer,
            "gold": truth,
            "steps_used": result.steps_used,
            "confidence": result.confidence,
        }
        if result.status in ("found", "partial"):
            filled += 1
            if absent:
                # filled something where truth is absent: wrong (hallucination)
                entry["judgment"] = "incorrect"
            elif _values_equal(result.answer, truth):
                correct += 1
                entry["judgment"] = "correct"
            else:
                entry["judgment"] = "incorrect"
        elif result.status == "not_found":
            if absent:
                abstained_correct += 1
                entry["judgment"] = "correct_abstention"
            else:
                entry["judgment"] = "missed"
        elif result.status == "conflicting":
            entry["judgment"] = "conflicting"
        else:
            entry["judgment"] = "error"
        steps_total += result.steps_used
        per_question.append(entry)

    n = max(1, len(results))
    return {
        "paper_id": paper_spec["paper_id"],
        "questions": per_question,
        "metrics": {
            "questions": len(results),
            "fill_rate": round(filled / n, 4),
            "precision": round(correct / filled, 4) if filled else 0.0,
            "correct_abstention_rate": round(abstained_correct / max(1, truth_absent or abstained_correct), 4)
            if abstained_correct
            else 0.0,
            "avg_steps": round(steps_total / n, 2),
            "duration_ms": duration_ms,
        },
        "meta": meta,
    }


async def run_baseline(
    paper_spec: dict[str, Any],
    client: Any,
    config: KnowledgeAgentConfig,
) -> dict[str, Any]:
    """Single long-context call with the whole paper (comparison baseline)."""
    field_schemas = paper_spec.get("fields", [])
    gold = paper_spec.get("gold", {})
    gaps = paper_spec.get("gaps", [])
    field_lines = "\n".join(
        f"- {f['name']} ({f.get('type', 'string')}): {f.get('description', '')}" for f in field_schemas
    )
    gap_lines = "\n".join(
        f"- {g['field_path']} (entity: {json.dumps(g.get('entity_context') or {})})" for g in gaps
    )
    prompt = (
        "Answer each question about the paper using ONLY the paper text.\n"
        f"Fields:\n{field_lines}\n\nGaps to fill:\n{gap_lines}\n\n"
        f"Paper text:\n{paper_spec['text']}\n\n"
        'Reply with ONLY a JSON object mapping field_path to the answer value, '
        'or null if the paper does not state it.'
    )
    started = time.monotonic()
    content = await client.chat(
        f"eval-baseline-{paper_spec['paper_id']}",
        [{"role": "user", "content": prompt}],
        max_tokens=2000,
        call_type="ka_eval_baseline",
        paper_id=paper_spec["paper_id"],
        temperature=config.temperature,
    )
    duration_ms = int((time.monotonic() - started) * 1000)
    from app.llm import parsers

    try:
        answers = parsers.parse_json_object(content)
    except Exception:
        answers = {}
    per_field = []
    for gap in gaps:
        fp = gap["field_path"]
        answer = answers.get(fp)
        truth = gold.get(fp)
        per_field.append(
            {
                "field_path": fp,
                "answer": answer,
                "gold": truth,
                "judgment": (
                    "correct"
                    if answer is not None and truth is not None and _values_equal(answer, truth)
                    else "incorrect"
                )
                if answer is not None
                else ("correct_abstention" if truth is None else "missed"),
            }
        )
    return {
        "paper_id": paper_spec["paper_id"],
        "baseline": True,
        "per_field": per_field,
        "duration_ms": duration_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Knowledge Agent evaluation harness")
    parser.add_argument("--gold", required=True, help="Path to gold set JSON")
    parser.add_argument("--out", default="ka_eval_report.json", help="Output report path")
    parser.add_argument(
        "--baseline", action="store_true", help="Also run the single long-context baseline"
    )
    args = parser.parse_args()

    from app.config import settings
    from app.llm.client import LLMClient

    config = KnowledgeAgentConfig.from_settings(settings)
    gold_set = load_gold_set(args.gold)
    client = LLMClient()

    async def _run() -> dict[str, Any]:
        reports = []
        for paper_spec in gold_set.get("papers", []):
            logger.info("evaluating paper=%s", paper_spec["paper_id"])
            reports.append(evaluate_paper(paper_spec, client, config))
        baseline_reports = []
        if args.baseline:
            for paper_spec in gold_set.get("papers", []):
                baseline_reports.append(await run_baseline(paper_spec, client, config))
        return {"agent": reports, "baseline": baseline_reports}

    try:
        report = asyncio.run(_run())
    finally:
        asyncio.run(client.aclose())

    # aggregate
    all_metrics = [p["metrics"] for p in report["agent"]]
    if all_metrics:
        aggregate = {
            "papers": len(all_metrics),
            "avg_fill_rate": round(sum(m["fill_rate"] for m in all_metrics) / len(all_metrics), 4),
            "avg_precision": round(sum(m["precision"] for m in all_metrics) / len(all_metrics), 4),
            "avg_steps": round(sum(m["avg_steps"] for m in all_metrics) / len(all_metrics), 2),
        }
    else:
        aggregate = {}
    report["aggregate"] = aggregate

    out_path = Path(args.out)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))
    print(f"report written to {out_path}")


if __name__ == "__main__":
    main()
