"""Embed chunks and search them with FAISS (CPU, inner product on normalised vectors)."""
import numpy as np
import faiss


class Embedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer   # lazy: heavy import
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks: list[str] = []

    def build(self, chunks: list[str]):
        if not chunks:
            raise ValueError("No text found in the document (is it a scanned PDF?).")
        self.chunks = chunks
        vectors = self.model.encode(chunks, normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(np.asarray(vectors, dtype="float32"))

    def search(self, query: str, k: int = 3) -> list[str]:
        if self.index is None:
            raise RuntimeError("Index not built. Call build() first.")
        k = min(k, len(self.chunks))          # FAISS returns -1 ids if k > number of chunks
        q = self.model.encode([query], normalize_embeddings=True)
        _, ids = self.index.search(np.asarray(q, dtype="float32"), k)
        return [self.chunks[int(i)] for i in ids[0] if int(i) >= 0]
