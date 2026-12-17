"""Numbering inference: hypotheses and joint per-group scoring."""

from .hypotheses import NumberingHypothesis, generate_hypotheses, parse_hint
from .inference import (
    HypothesisScore,
    Observation,
    infer_numbering,
    infer_panel_offset,
    score_hypothesis,
)

__all__ = [
    "HypothesisScore",
    "NumberingHypothesis",
    "Observation",
    "generate_hypotheses",
    "infer_numbering",
    "infer_panel_offset",
    "parse_hint",
    "score_hypothesis",
]
