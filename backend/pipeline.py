"""Full RAG + verification pipeline (project plan Section 7.1).

Documents may be PDF (including scanned/picture pages, read with OCR),
DOCX or PPTX — see backend/document_loader.py.
"""
import time
from .document_loader import extract_text
from .chunker import chunk_text
from .embeddings import Embedder
from .generator import generate_answer


class RAGPipeline:
    def __init__(self, generator_model: str = "llama3.2:1b", top_k: int = 3):
        self.embedder = Embedder()
        self.generator_model = generator_model
        self.top_k = top_k

    def ingest_document(self, file_path: str) -> int:
        """Extract, chunk, embed and index a PDF/DOCX/PPTX document.

        Returns the number of chunks indexed (0 if no text was found).
        """
        text = extract_text(file_path)
        chunks = chunk_text(text)
        if chunks:
            self.embedder.build(chunks)
        return len(chunks)

    # Backwards-compatible name used by earlier code and tests.
    def ingest_pdf(self, pdf_path: str) -> int:
        return self.ingest_document(pdf_path)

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
