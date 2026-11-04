"""Run a detector on a labelled dataset and save metrics to CSV (plan Section 10).

Input CSV columns (see eval/label_template.csv):
    sentence    one answer sentence      (alias: answer_sentence)
    passages    retrieved chunks joined by " ||| "
    gold        "supported" or "unsupported"
    split       optional: "val" or "test" (use --split to pick one)

Positive class = "unsupported" (a hallucination). Output: one row per experiment in
eval/results/results.csv.

Usage (from the repo root):
    python eval/run_evaluation.py --detector nli --dataset data/test_set.csv --threshold 0.5
    python eval/run_evaluation.py --detector llm_judge --model qwen2.5:3b --dataset data/test_set.csv
"""
import argparse
import csv
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:               # lets "python eval/run_evaluation.py" find backend/
    sys.path.insert(0, str(ROOT))

from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score  # noqa: E402

PASSAGE_SEP = " ||| "
ERROR_PREFIXES = ("ollama_error", "could_not_parse")
RESULT_FIELDS = ["date", "detector", "model", "threshold", "dataset", "split",
                 "n_examples", "n_unsupported", "tp", "fp", "fn", "tn",
                 "precision", "recall", "f1", "auroc", "latency_mean_s", "n_errors"]


def load_detector(name: str, threshold: float = 0.5, model: str | None = None):
    # Imported here so that tests and --help do not need torch.
    if name == "nli":
        from backend.detectors.nli_detector import NLIDetector
        return NLIDetector(threshold=threshold)
    if name == "llm_judge":
        from backend.detectors.llm_judge import LLMJudgeDetector
        return LLMJudgeDetector(model=model) if model else LLMJudgeDetector()
    raise ValueError(f"unknown detector: {name}")


def load_dataset(path: str, split: str | None = None) -> list[dict]:
    """Read and validate the labelled CSV. Blank template rows are skipped."""
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if "sentence" not in fields and "answer_sentence" in fields:
            sent_col = "answer_sentence"
        else:
            sent_col = "sentence"
        missing = [c for c in (sent_col, "passages", "gold") if c not in fields]
        if missing:
            raise ValueError(f"{path}: missing column(s) {missing}. Found: {fields}")
        raw = list(reader)

    rows = []
    for i, r in enumerate(raw, start=2):          # line 1 is the header
        sentence = (r.get(sent_col) or "").strip()
        if not sentence:                          # empty template row
            continue
        gold = (r.get("gold") or "").strip().lower()
        if gold not in ("supported", "unsupported"):
            raise ValueError(f"{path}, line {i}: gold must be 'supported' or "
                             f"'unsupported', got {r.get('gold')!r}")
        if split and (r.get("split") or "").strip().lower() != split:
            continue
        rows.append({"sentence": sentence, "gold": gold,
                     "passages": r.get("passages") or ""})
    return rows


def evaluate(detector, rows: list[dict]):
    """Return (metrics dict, per-example prediction rows)."""
    y_true, y_pred, y_score, latencies, preds = [], [], [], [], []
    n_errors = 0
    for r in rows:
        passages = [p for p in r["passages"].split(PASSAGE_SEP) if p.strip()]
        t0 = time.time()
        verdicts = detector.verify(r["sentence"], passages)
        latencies.append(time.time() - t0)
        if not verdicts:
            continue
        # A row counts as unsupported if any of its sentences is unsupported.
        pred_unsup = any(v.label == "unsupported" for v in verdicts)
        # v.score = P(supported). The positive class is "unsupported", so flip it.
        unsup_score = 1.0 - min(v.score for v in verdicts)
        if any(v.reason.startswith(ERROR_PREFIXES) for v in verdicts):
            n_errors += 1
        y_true.append(1 if r["gold"] == "unsupported" else 0)
        y_pred.append(1 if pred_unsup else 0)
        y_score.append(unsup_score)
        preds.append({"sentence": r["sentence"], "gold": r["gold"],
                      "pred": "unsupported" if pred_unsup else "supported",
                      "score_unsupported": round(unsup_score, 4),
                      "reason": "; ".join(v.reason for v in verdicts if v.reason)})

    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    tn = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 0)
    metrics = {
        "n_examples": len(y_true),
        "n_unsupported": sum(y_true),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "auroc": round(roc_auc_score(y_true, y_score), 4) if len(set(y_true)) > 1 else "",
        "latency_mean_s": round(sum(latencies) / len(latencies), 3) if latencies else "",
        "n_errors": n_errors,
    }
    return metrics, preds


def append_result(path: Path, result: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        with open(path, encoding="utf-8", newline="") as f:
            header = next(csv.reader(f), [])
        if header != RESULT_FIELDS:
            raise SystemExit(f"{path} has an old column layout. Rename or delete it, "
                             f"then run again.")
    write_header = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(result)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", choices=["nli", "llm_judge"], required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", choices=["val", "test"], default=None,
                    help="use only rows whose 'split' column equals this value")
    ap.add_argument("--threshold", type=float, default=0.5, help="NLI threshold")
    ap.add_argument("--model", default=None, help="Ollama model for llm_judge")
    ap.add_argument("--output", default="eval/results/results.csv")
    ap.add_argument("--predictions", default=None,
                    help="optional CSV path for per-example predictions (error analysis)")
    args = ap.parse_args()

    rows = load_dataset(args.dataset, args.split)
    if not rows:
        raise SystemExit("No usable rows in the dataset (check the file and --split).")
    detector = load_detector(args.detector, args.threshold, args.model)
    metrics, preds = evaluate(detector, rows)

    result = {
        "date": str(date.today()),
        "detector": detector.name,
        "model": getattr(detector, "model", "") if args.detector == "llm_judge"
                 else "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
        "threshold": args.threshold if args.detector == "nli" else "",
        "dataset": Path(args.dataset).name,
        "split": args.split or "all",
        **metrics,
    }
    append_result(Path(args.output), result)

    if args.predictions:
        out = Path(args.predictions)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(preds[0].keys()))
            w.writeheader()
            w.writerows(preds)
    print(result)
    if metrics["n_errors"]:
        print(f"WARNING: {metrics['n_errors']} example(s) had judge errors "
              f"(Ollama not running or unparseable answer); they count as 'unsupported'.")


if __name__ == "__main__":
    main()
