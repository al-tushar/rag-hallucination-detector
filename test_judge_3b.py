from backend.detectors import LLMJudgeDetector

passages = [
    "A process is a program in execution.",
    "The operating system schedules processes on the CPU.",
]

answer = (
    "A process is a program in execution. "
    "The moon is made of cheese."
)

for model_name in ["llama3.2:1b", "qwen2.5:3b"]:
    print(f"\n=== {model_name} ===")
    det = LLMJudgeDetector(model=model_name)
    for r in det.verify(answer, passages):
        status = "SUPPORTED" if r.label == "supported" else "UNSUPPORTED"
        print(f"[{status}] :: {r.sentence}")
        print(f"    reason: {r.reason}")