# API

## `backend.document_loader.extract_text_from_pdf(file_path) -> str`

Returns the full text of a PDF file.

## `backend.chunker.chunk_text(text, chunk_size=800, overlap=150) -> list[str]`

Sliding-window chunking with normalised whitespace.

## `backend.embeddings.Embedder`

- `build(chunks)` — encode and build the FAISS index.
- `search(query, k=3) -> list[str]` — return the top-k chunks (at most the number of
  chunks that exist). `build([])` raises `ValueError` (e.g. a scanned PDF with no text).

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
- `LLMJudgeDetector(model="qwen2.5:3b")` — few-shot YES/NO prompt (a JSON prompt failed on
  the 1B model, see `decisions.md`). Network/server errors are retried; an unparseable
  answer is **not** retried (temperature 0 gives the same text) and is treated as
  `unsupported` with reason `could_not_parse: ...`. Errors get reason `ollama_error: ...`
  and are counted in `n_errors` by the evaluation script. `parse_answer(text)` is a
  static helper that is unit-tested.
- Heavy detectors are imported lazily: `from backend.detectors import NLIDetector` only
  loads torch when the name is first used.

## `backend.pipeline.RAGPipeline`

- `ingest_pdf(pdf_path) -> int` — number of chunks indexed.
- `answer(question, detector=None) -> dict` — answer, passages, per-sentence verdicts,
  and latency breakdown.

## Eval

```bash
python eval/run_evaluation.py --detector nli --dataset data/test_set.csv --threshold 0.5
python eval/run_evaluation.py --detector llm_judge --model qwen2.5:3b --dataset data/test_set.csv
```

Input CSV columns: `sentence` (alias `answer_sentence`), `passages` (chunks joined by
`" ||| "`), `gold` (`supported`/`unsupported`), optional `split` (`val`/`test`, selected
with `--split`). Blank rows are skipped; a missing column or invalid `gold` stops the run
with a clear message. Options: `--threshold` (NLI), `--model` (LLM judge), `--split`,
`--output`, `--predictions` (per-example CSV for error analysis).
