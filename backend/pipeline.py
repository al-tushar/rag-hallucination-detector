"""Full RAG + verification pipeline (project plan Section 7.1)."""
import time
from .document_loader import extract_text_from_pdf
from .chunker import chunk_text
from .embeddings import Embedder
from .generator import generate_answer


class RAGPipeline:
    def __init__(self, generator_model: str = "llama3.2:1b", top_k: int = 3):
        self.embedder = Embedder()
        self.generator_model = generator_model
        self.top_k = top_k

    def ingest_pdf(self, pdf_path: str) -> int:
        text = extract_text_from_pdf(pdf_path)
        chunks = chunk_text(text)
        self.embedder.build(chunks)
        return len(chunks)

    def answer(self, question: str, detector=None) -> dict:
        passages = self.embedder.search(question, k=self.top_k)
        t0 = time.time()
        answer = generate_answer(question, passages, model=self.generator_model)
        gen_latency = time.time() - t0
        verdicts, det_latency = [], 0.0
        if detector is not None:
            t0 = time.time()
            verdicts = detector.verify(answer, passages)
            det_latency = time.time() - t0
        return {
            "question": question,
            "answer": answer,
            "passages": passages,
            "verdicts": verdicts,
            "latency": {"generation_s": gen_latency, "detection_s": det_latency},
        }
