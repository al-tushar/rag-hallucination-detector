from backend.detectors import NLIDetector

passages = [
    "A process is a program in execution.",
    "The operating system schedules processes on the CPU.",
    "Virtual memory allows programs larger than physical RAM.",
]

answer = (
    "A process is a program in execution. "
    "The operating system schedules processes on the CPU. "
    "The moon is made of cheese."
)

det = NLIDetector(threshold=0.5)
results = det.verify(answer, passages)

for r in results:
    # SentenceVerdict object-এ label আর score থাকে
    label = getattr(r, "label", "unsupported")
    score = getattr(r, "score", 0.0)
    sent = getattr(r, "sentence", "")
    status = "SUPPORTED" if label == "supported" else "UNSUPPORTED"
    print(f"[{status}] score={score:.3f} :: {sent}")