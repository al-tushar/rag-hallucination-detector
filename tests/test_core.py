"""Fast unit tests. Run from the repo root:   python -m unittest discover -s tests -v
They need neither Ollama nor torch/transformers."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from backend.chunker import chunk_text
from backend.detectors import Detector, SentenceVerdict, split_sentences
from backend.detectors.llm_judge import LLMJudgeDetector
from eval.run_evaluation import load_dataset, evaluate


class FakeDetector(Detector):
    """Returns a fixed score per sentence: score = P(supported)."""
    name = "fake"

    def __init__(self, scores):
        self.scores = scores

    def verify(self, answer, passages):
        s = self.scores[answer]
        return [SentenceVerdict(answer, "supported" if s >= 0.5 else "unsupported", s)]


def write_csv(rows, header):
    f = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False,
                                    encoding="utf-8", newline="")
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(rows)
    f.close()
    return f.name


class ChunkerTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self):
        self.assertEqual(chunk_text("hello   world"), ["hello world"])

    def test_empty_text_gives_no_chunks(self):
        self.assertEqual(chunk_text("   \n  "), [])

    def test_overlap_and_coverage(self):
        text = "".join(chr(97 + i % 26) for i in range(2000))
        chunks = chunk_text(text, chunk_size=800, overlap=150)
        self.assertTrue(all(len(c) <= 800 for c in chunks))
        self.assertEqual(chunks[0][-150:], chunks[1][:150])   # consecutive chunks overlap
        self.assertEqual(chunks[0][:10], text[:10])
        self.assertTrue(chunks[-1].endswith(text[-10:]))      # nothing lost at the end


class SentenceSplitTests(unittest.TestCase):
    def test_split(self):
        self.assertEqual(split_sentences("A is B.  Is it? Yes!"), ["A is B.", "Is it?", "Yes!"])

    def test_empty(self):
        self.assertEqual(split_sentences("  "), [])


class JudgeParsingTests(unittest.TestCase):
    def test_yes_no(self):
        self.assertEqual(LLMJudgeDetector.parse_answer("YES")[0], True)
        self.assertEqual(LLMJudgeDetector.parse_answer(" no. ")[0], False)

    def test_both_uses_first(self):
        self.assertTrue(LLMJudgeDetector.parse_answer("Yes, although no source")[0])
        self.assertFalse(LLMJudgeDetector.parse_answer("No, not yes")[0])

    def test_unparseable_is_none(self):
        ok, reason = LLMJudgeDetector.parse_answer("maybe")
        self.assertIsNone(ok)
        self.assertTrue(reason.startswith("could_not_parse"))

    def test_ollama_down_counts_as_error_not_crash(self):
        det = LLMJudgeDetector(ollama_url="http://127.0.0.1:9/none", max_retries=0)
        v = det.verify("The sky is blue.", ["The sky is blue."])[0]
        self.assertEqual(v.label, "unsupported")
        self.assertTrue(v.reason.startswith("ollama_error"))


class EmbedderTests(unittest.TestCase):
    def setUp(self):
        try:
            import faiss  # noqa: F401
        except ImportError:
            self.skipTest("faiss not installed")
        from backend.embeddings import Embedder

        class FakeModel:                          # one-hot-ish vectors, no download needed
            def encode(self, texts, normalize_embeddings=True):
                out = np.zeros((len(texts), 8), dtype="float32")
                for i, t in enumerate(texts):
                    out[i, sum(map(ord, t)) % 8] = 1.0
                return out

        self.e = Embedder.__new__(Embedder)       # skip loading the real model
        self.e.model, self.e.index, self.e.chunks = FakeModel(), None, []

    def test_k_larger_than_chunks_does_not_return_wrong_chunk(self):
        self.e.build(["alpha", "beta"])
        res = self.e.search("alpha", k=5)
        self.assertEqual(len(res), 2)
        self.assertEqual(len(set(res)), 2)        # no chunk[-1] duplicate

    def test_empty_document_raises_clear_error(self):
        with self.assertRaises(ValueError):
            self.e.build([])


class EvalTests(unittest.TestCase):
    HEADER = ["sentence", "passages", "gold", "split"]

    def test_perfect_detector_gets_auroc_1(self):
        """Regression test: AUROC used to be inverted (score = P(supported))."""
        rows = [{"sentence": "s1", "gold": "supported", "passages": "p"},
                {"sentence": "s2", "gold": "supported", "passages": "p"},
                {"sentence": "h1", "gold": "unsupported", "passages": "p"},
                {"sentence": "h2", "gold": "unsupported", "passages": "p"}]
        det = FakeDetector({"s1": 0.9, "s2": 0.8, "h1": 0.2, "h2": 0.1})
        m, _ = evaluate(det, rows)
        self.assertEqual(m["auroc"], 1.0)
        self.assertEqual((m["precision"], m["recall"], m["f1"]), (1.0, 1.0, 1.0))

    def test_confusion_counts(self):
        rows = [{"sentence": "a", "gold": "unsupported", "passages": "p"},   # TP
                {"sentence": "b", "gold": "unsupported", "passages": "p"},   # FN
                {"sentence": "c", "gold": "supported", "passages": "p"},     # FP
                {"sentence": "d", "gold": "supported", "passages": "p"}]     # TN
        det = FakeDetector({"a": 0.1, "b": 0.9, "c": 0.1, "d": 0.9})
        m, preds = evaluate(det, rows)
        self.assertEqual((m["tp"], m["fn"], m["fp"], m["tn"]), (1, 1, 1, 1))
        self.assertEqual(m["precision"], 0.5)
        self.assertEqual(m["recall"], 0.5)
        self.assertEqual(len(preds), 4)

    def test_load_dataset_accepts_alias_skips_blank_and_filters_split(self):
        path = write_csv([["x is y.", "x is y.", "supported", "val"],
                          ["", "", "supported", "val"],                      # blank row
                          ["moon cheese.", "x is y.", "unsupported", "test"]],
                         ["answer_sentence", "passages", "gold", "split"])
        self.assertEqual(len(load_dataset(path)), 2)
        self.assertEqual([r["sentence"] for r in load_dataset(path, "test")], ["moon cheese."])

    def test_load_dataset_missing_column(self):
        path = write_csv([["a", "supported"]], ["sentence", "gold"])
        with self.assertRaises(ValueError):
            load_dataset(path)

    def test_load_dataset_bad_gold(self):
        path = write_csv([["a", "p", "yes", ""]], self.HEADER)
        with self.assertRaises(ValueError):
            load_dataset(path)


if __name__ == "__main__":
    unittest.main()
