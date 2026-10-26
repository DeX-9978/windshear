"""Knowledge Agent: per-paper mini agentic system that answers targeted
questions against the paper's full text to fill or correct extraction gaps.

Public entry points:
- run_knowledge_agent(...)  (app.knowledge_agent.graph)
- merge_results(...)        (app.knowledge_agent.merge)
"""
from app.knowledge_agent.config import KnowledgeAgentConfig
from app.knowledge_agent.contracts import (
    EntityContext,
    Evidence,
    FieldDef,
    Gap,
    GapReason,
    QuestionResult,
)

__all__ = [
    "KnowledgeAgentConfig",
    "EntityContext",
    "Evidence",
    "FieldDef",
    "Gap",
    "GapReason",
    "QuestionResult",
]
