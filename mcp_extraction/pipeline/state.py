from __future__ import annotations

import asyncio

from mcp_extraction.config import Settings, settings
from mcp_extraction.llm.client import LLMClient
from mcp_extraction.models import ExtractionContext, Paper, RunResult, RunStatus


class RunState:
    """Per-run shared state: result record, emitter, cancel flag, budgets."""

    def __init__(
        self,
        run_id: str,
        *,
        input_type: str,
        query: str | None,
        context: ExtractionContext,
        dataset_name: str | None,
        log_prompts: bool,
        papers: list[Paper],
        owner: str = "_local",
        settings_obj: Settings | None = None,
        client: LLMClient | None = None,
    ) -> None:
        from mcp_extraction.pipeline.events import EventEmitter

        self.run_id = run_id
        self.owner = owner
        self.settings = settings_obj or settings
        self.client = client or LLMClient()
        self.emitter = EventEmitter(run_id)
        self.cancel_event = asyncio.Event()
        self.input_type = input_type
        self.query = query
        self.context = context
        self.dataset_name = dataset_name
        self.log_prompts = log_prompts
        self.papers = papers
        self.ranked_pool_remaining: list[Paper] = []  # untried ranked candidates for top-up
        self.job_step_count = 0
        self.max_papers: int | None = None  # per-run override for search_results_per_round
        self.domain: str | None = None
        self.domain_knowledge: str | None = None
        self.domain_extraction_rules: list[str] = []
        self.reformulated_query: str | None = None
        self.result = RunResult(
            run_id=run_id,
            status=RunStatus.PENDING,
            input_type=input_type,  # type: ignore[arg-type]
            query=query,
            context=context,
            dataset_name=dataset_name,
        )

    def request_cancel(self) -> None:
        self.cancel_event.set()

    @property
    def cancelled(self) -> bool:
        return self.cancel_event.is_set()
