"""Detector A: NLI-based entailment checking (DeBERTa-v3, free, local)."""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from .base import Detector, SentenceVerdict, split_sentences


class NLIDetector(Detector):
    name = "nli_deberta"

    def __init__(self, model_name: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
                 threshold: float = 0.5, device: str | None = None):
        self.threshold = threshold          # tuned on a validation split (Section 9.1)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(self.device).eval()
        # Find the entailment class id robustly (label names differ across checkpoints)
        self.entail_id = next(i for i, lab in self.model.config.id2label.items()
                              if "entail" in lab.lower())

    def _entailment_prob(self, premise: str, hypothesis: str) -> float:
        enc = self.tokenizer(premise, hypothesis, truncation=True, max_length=512,
                             return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = self.model(**enc).logits
        probs = torch.softmax(logits, dim=-1)[0]
        return float(probs[self.entail_id].item())

    def verify(self, answer: str, passages: list[str]) -> list[SentenceVerdict]:
        verdicts = []
        for sentence in split_sentences(answer):
            # max entailment across passages (Section 9.1)
            score = max((self._entailment_prob(p, sentence) for p in passages), default=0.0)
            label = "supported" if score >= self.threshold else "unsupported"
            verdicts.append(SentenceVerdict(sentence=sentence, label=label, score=score))
        return verdicts
