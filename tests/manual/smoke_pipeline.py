"""Manual check: PDF -> chunks -> embeddings -> FAISS -> Ollama. Run from the repo root:
    python tests/manual/smoke_pipeline.py
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.pipeline import RAGPipeline

p = RAGPipeline()
n = p.ingest_pdf("data/sample.pdf")
print(f"Indexed {n} chunks\n")

r = p.answer("What is the main topic of this document?")
print("ANSWER:\n", r["answer"])
print("\nLATENCY:", r["latency"])
for i, pas in enumerate(r["passages"], 1):
    print(f"\n--- Passage {i} ---\n{pas[:300]}")
