"""Detector B: LLM-as-judge through Ollama.

Uses YES/NO prompt with few-shot examples. JSON prompt was tried and failed
on 1B model — documented in docs/decisions.md.
"""
import re
import requests
from .base import Detector, SentenceVerdict, split_sentences


PROMPT_TEMPLATE = """You are a strict fact-checker.

EXAMPLE 1
Passages: Cats are mammals. Dogs are mammals.
Sentence: Cats are mammals.
Answer: YES

EXAMPLE 2
Passages: Cats are mammals.
Sentence: Fish can fly.
Answer: NO

Now your turn.
Passages: {passages}
Sentence: {sentence}
Answer (YES or NO only):"""


class LLMJudgeDetector(Detector):
    name = "llm_judge_ollama"

    def __init__(self, model: str = "llama3.2:1b",
                 ollama_url: str = "http://localhost:11434/api/generate",
                 temperature: float = 0.0, max_retries: int = 2):
        self.model = model
        self.ollama_url = ollama_url
        self.temperature = temperature
        self.max_retries = max_retries

    def _judge(self, sentence: str, passages: list[str]) -> tuple[bool, str]:
        prompt = PROMPT_TEMPLATE.format(
            passages="\n".join(passages), sentence=sentence
        )
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(self.ollama_url, json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": self.temperature},
                }, timeout=300)
                resp.raise_for_status()
                text = resp.json().get("response", "").strip().upper()
            except Exception as e:
                if attempt == self.max_retries:
                    return False, f"ollama_error: {e}"
                continue

            yes_match = re.search(r"\bYES\b", text)
            no_match = re.search(r"\bNO\b", text)
            if yes_match and not no_match:
                return True, "YES"
            if no_match and not yes_match:
                return False, "NO"
            if yes_match and no_match:
                if yes_match.start() < no_match.start():
                    return True, "YES (both found)"
                return False, "NO (both found)"
            if attempt == self.max_retries:
                return False, f"could_not_parse: {text[:80]}"

    def verify(self, answer: str, passages: list[str]) -> list[SentenceVerdict]:
        verdicts = []
        for sentence in split_sentences(answer):
            supported, reason = self._judge(sentence, passages)
            verdicts.append(SentenceVerdict(
                sentence=sentence,
                label="supported" if supported else "unsupported",
                score=1.0 if supported else 0.0,
                reason=reason,
            ))
        return verdicts