"""Run a detector on a labelled dataset and save metrics to CSV (Section 10).

Input CSV columns: sentence, gold (supported/unsupported)
Output: one row per experiment in eval/results/results.csv
"""
import argparse
import csv
import time
from datetime import date
from pathlib import Path

from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

from backend.detectors import NLIDetector, LLMJudgeDetector


def load_detector(name: str, **kwargs):
    if name == "nli":
        return NLIDetector(**kwargs)
    if name == "llm_judge":
        return LLMJudgeDetector(**kwargs)
    raise ValueError(f"unknown detector: {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", choices=["nli", "llm_judge"], required=True)
    ap.add_argument("--dataset", required=True, help="CSV with columns: sentence, gold, passages")
    ap.add_argument("--output", default="eval/results/results.csv")
    args = ap.parse_args()

    detector = load_detector(args.detector)
    rows = list(csv.DictReader(open(args.dataset, encoding="utf-8")))

    y_true, y_pred, y_score, latencies = [], [], [], []
    for r in rows:
        passages = r["passages"].split(" ||| ")
        t0 = time.time()
        v = detector.verify(r["sentence"], passages)[0]
        latencies.append(time.time() - t0)
        y_true.append(1 if r["gold"] == "unsupported" else 0)
        y_pred.append(1 if v.label == "unsupported" else 0)
        y_score.append(v.score)

    result = {
        "date": str(date.today()),
        "detector": detector.name,
        "dataset": Path(args.dataset).name,
        "n_examples": len(rows),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "auroc": round(roc_auc_score(y_true, y_score), 4) if len(set(y_true)) > 1 else "",
        "latency_mean_s": round(sum(latencies) / len(latencies), 3),
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=result.keys())
        if write_header:
            w.writeheader()
        w.writerow(result)
    print(result)


if __name__ == "__main__":
    main()
