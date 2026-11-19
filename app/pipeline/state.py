from __future__ import annotations

import asyncio

from app.config import Settings, settings
from app.llm.client import LLMClient
from app.models import ExtractionContext, Paper, RunResult, RunStatus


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
        settings_obj: Settings | None = None,
        client: LLMClient | None = None,
    ) -> None:
        from app.pipeline.events import EventEmitter

        self.run_id = run_id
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
        self.job_step_count = 0
        self.alignment_template = None
        self.dataset_rowids: list[int] = []
        self.dataset_row_keys: list[tuple[str, int]] = []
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
