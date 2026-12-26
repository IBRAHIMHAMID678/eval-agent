"""eval-agent: an LLM-as-judge harness for grading chatbot / RAG answers."""

from eval_agent.corrector import apply_corrections
from eval_agent.schemas import (
    ClaimVerdict,
    ComparisonVerdict,
    Correction,
    HallucinationResult,
    MetricScore,
    UsageStats,
    Verdict,
)
from eval_agent.judge import JudgeAgent

__all__ = [
    "JudgeAgent",
    "Verdict",
    "ComparisonVerdict",
    "MetricScore",
    "HallucinationResult",
    "ClaimVerdict",
    "Correction",
    "apply_corrections",
    "UsageStats",
]
__version__ = "0.1.0"
