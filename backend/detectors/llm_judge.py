"""Detector B: LLM-as-judge through Ollama.

Uses a YES/NO prompt with few-shot examples. A JSON prompt was tried and failed
on the 1B model (see docs/decisions.md).

Default model is qwen2.5:3b (decision log, 2026-10-14). Pass model="llama3.2:1b"
to reproduce the 1B baseline.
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

# Reasons that mean "the judge did not really answer" (counted as errors in eval).
ERROR_PREFIXES = ("ollama_error", "could_not_parse")


class LLMJudgeDetector(Detector):
    name = "llm_judge_ollama"

    def __init__(self, model: str = "qwen2.5:3b",
                 ollama_url: str = "http://localhost:11434/api/generate",
                 temperature: float = 0.0, max_retries: int = 2):
        self.model = model
        self.ollama_url = ollama_url
        self.temperature = temperature
        self.max_retries = max_retries      # retries only for network/server errors

    @staticmethod
    def parse_answer(text: str):
        """Return (True|False|None, reason). None means the text had no YES/NO."""
        text = text.strip().upper()
        yes = re.search(r"\bYES\b", text)
        no = re.search(r"\bNO\b", text)
        if yes and not no:
            return True, "YES"
        if no and not yes:
            return False, "NO"
        if yes and no:                       # both present: trust whichever comes first
            return (True, "YES (both found)") if yes.start() < no.start() \
                else (False, "NO (both found)")
        return None, f"could_not_parse: {text[:80]}"

    def _ask(self, prompt: str) -> str:
        """Call Ollama. Retries on errors only (temperature 0 -> same text every time)."""
        last_error = None
        for _ in range(self.max_retries + 1):
            try:
                resp = requests.post(self.ollama_url, json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": self.temperature},
                }, timeout=300)
                resp.raise_for_status()
                return resp.json().get("response", "")
            except Exception as e:           # connection refused, timeout, HTTP error
                last_error = e
        raise RuntimeError(f"ollama_error: {last_error}")

    def _judge(self, sentence: str, passages: list[str]) -> tuple[bool, str]:
        prompt = PROMPT_TEMPLATE.format(passages="\n".join(passages), sentence=sentence)
        try:
            text = self._ask(prompt)
        except RuntimeError as e:
            return False, str(e)
        supported, reason = self.parse_answer(text)
        return (supported is True), reason   # unparseable -> treated as unsupported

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
