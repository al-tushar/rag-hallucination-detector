from backend.detectors import LLMJudgeDetector

passages = [
    "A process is a program in execution.",
    "The operating system schedules processes on the CPU.",
]

answer = (
    "A process is a program in execution. "
    "The moon is made of cheese."
)

det = LLMJudgeDetector(model="qwen2.5:3b")
results = det.verify(answer, passages)

for r in results:
    if hasattr(r, "label"):
        label = r.label
        sent = getattr(r, "sentence", "")
    else:
        label = "supported" if r.get("supported") else "unsupported"
        sent = r.get("sentence", "")
    status = "SUPPORTED" if label == "supported" else "UNSUPPORTED"
    print(f"[{status}] :: {sent}")
    print(f"    reason: {getattr(r, 'reason', '')}")