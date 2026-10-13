# API

## `backend.document_loader.extract_text_from_pdf(file_path) -> str`

Returns the full text of a PDF file.

## `backend.chunker.chunk_text(text, chunk_size=800, overlap=150) -> list[str]`

Sliding-window chunking with normalised whitespace.

## `backend.embeddings.Embedder`

- `build(chunks)` — encode and build the FAISS index.
- `search(query, k=3) -> list[str]` — return the top-k chunks.

## `backend.generator.generate_answer(question, passages, model="llama3.2:1b") -> str`

Calls Ollama with a fixed system prompt: answer only from the context, admit when
the answer is not in the context.

## Detectors

```python
class Detector(ABC):
    def verify(self, answer: str, passages: list[str]) -> list[SentenceVerdict]
```

`SentenceVerdict` fields: `sentence`, `label` (`supported`/`unsupported`), `score`
(confidence 0–1), `reason`.

- `NLIDetector(threshold=0.5)` — DeBERTa-v3 MNLI; score = max entailment probability
  across passages.
- `LLMJudgeDetector(model="llama3.2:1b")` — JSON yes/no + reason; unparseable output is
  retried, then treated as unsupported.

## `backend.pipeline.RAGPipeline`

- `ingest_pdf(pdf_path) -> int` — number of chunks indexed.
- `answer(question, detector=None) -> dict` — answer, passages, per-sentence verdicts,
  and latency breakdown.

## Eval

```bash
python eval/run_evaluation.py --detector nli --dataset data/test_set.csv
```

Input CSV columns: `sentence`, `gold` (`supported`/`unsupported`), `passages`
(chunks joined by `" ||| "`).
