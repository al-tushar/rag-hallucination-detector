"""Detectors. Heavy ones (torch / requests) are imported lazily on first use."""
from .base import Detector, SentenceVerdict, split_sentences

__all__ = ["Detector", "SentenceVerdict", "split_sentences",
           "NLIDetector", "LLMJudgeDetector"]


def __getattr__(name):
    if name == "NLIDetector":
        from .nli_detector import NLIDetector
        return NLIDetector
    if name == "LLMJudgeDetector":
        from .llm_judge import LLMJudgeDetector
        return LLMJudgeDetector
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
