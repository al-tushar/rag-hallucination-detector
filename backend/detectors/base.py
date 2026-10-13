"""Common detector interface (project plan Section 7.3).

verify(answer, passages) -> list of SentenceVerdict
Both detectors implement this, so they can be swapped and compared fairly.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
import re


@dataclass
class SentenceVerdict:
    sentence: str
    label: str            # "supported" | "unsupported"
    score: float          # confidence in [0, 1]
    reason: str = ""


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


class Detector(ABC):
    name: str = "base"

    @abstractmethod
    def verify(self, answer: str, passages: list[str]) -> list[SentenceVerdict]:
        ...
