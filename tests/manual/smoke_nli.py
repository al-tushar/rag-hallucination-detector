"""Manual check of the NLI detector:  python tests/manual/smoke_nli.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.detectors import NLIDetector

passages = [
    "A process is a program in execution.",
    "The operating system schedules processes on the CPU.",
    "Virtual memory allows programs larger than physical RAM.",
]
answer = ("A process is a program in execution. "
          "The operating system schedules processes on the CPU. "
          "The moon is made of cheese.")

det = NLIDetector(threshold=0.5)
for r in det.verify(answer, passages):
    status = "SUPPORTED" if r.label == "supported" else "UNSUPPORTED"
    print(f"[{status}] score={r.score:.3f} :: {r.sentence}")
