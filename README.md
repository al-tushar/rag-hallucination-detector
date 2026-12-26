# RAG Hallucination Detector

A **sentence-level verification layer** for Retrieval-Augmented Generation (RAG)
systems. Upload a document, ask a question, and every sentence of the
AI-generated answer is checked against the retrieved source passages and
labelled **supported** (green) or **unsupported** (red — a possible
hallucination).

> **Course project** — Software Documentation Specifications & Standards (SDSS),
> Zhengzhou University.
> **Author:** Abdullah Al Tushar (202380090155)

<!-- Screenshot: save a screenshot of the running app as docs/screenshot.png
     and uncomment the next line.
![demo screenshot](docs/screenshot.png)
-->

## Features

- **Multi-format documents** — PDF, DOCX and PPTX
  - **Scanned / picture PDFs** are read automatically with **OCR**
    (RapidOCR — no separate Tesseract install needed)
  - DOCX: paragraphs and tables · PPTX: slide text, tables and speaker notes
  - Legacy `.ppt` files must first be saved as `.pptx` in PowerPoint
- **Retrieval pipeline** — text is chunked (800 characters, 150 overlap),
  embedded with `all-MiniLM-L6-v2` and indexed in **FAISS**; the top-3
  passages are retrieved for each question
- **Grounded generation** — a local LLM (Ollama, `llama3.2:1b`,
  temperature 0) answers **only** from the retrieved passages and admits
  when the answer is not in the document
- **Two interchangeable detectors** behind one common interface
  `verify(answer, passages)`:
  - **Detector A — NLI:** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`,
    maximum entailment probability across passages vs. a tunable threshold
    (default 0.5, adjustable in the sidebar)
  - **Detector B — LLM-as-judge:** a local Ollama model answers a fixed
    YES/NO few-shot prompt (`qwen2.5:3b` by default)
- **Trust score** — percentage of supported sentences, supported /
  unsupported counts, per-sentence verdicts with confidence scores,
  retrieved source passages, and generation/detection latency
- **Local and private** — documents, generation and judging never leave
  your machine; no paid API is used
- **Fast startup** — models load lazily on first use and are cached for
  the session, so the home page opens immediately

## Key experimental findings

Recorded in [`docs/decisions.md`](docs/decisions.md):

| Test | Result |
|------|--------|
| NLI detector, supported sentence | score **> 0.99** |
| NLI detector, hallucinated sentence ("The moon is made of cheese") | score **0.19** |
| LLM judge `llama3.2:1b`, same 2 sentences | **1/2** correct — even a literally copied sentence was judged unsupported |
| LLM judge `qwen2.5:3b`, same 2 sentences | **2/2** correct |
| 1B judge, JSON prompt vs YES/NO prompt | JSON format degraded accuracy; YES/NO few-shot adopted |

**Conclusion:** judge model size is a critical design parameter — 1B is
unusable as a judge, 3B is the minimum viable size. The NLI detector is the
recommended default.

## How it works

```mermaid
flowchart LR
    UI[Streamlit UI] --> P[RAGPipeline]
    P --> L[Document loader<br/>PDF / DOCX / PPTX / OCR]
    P --> C[Chunker<br/>800 chars, 150 overlap]
    P --> E[all-MiniLM-L6-v2 embedder]
    E --> F[(FAISS index)]
    P --> G[Ollama llama3.2:1b<br/>generator]
    P --> D{Detector}
    D -->|A| N[DeBERTa-v3 NLI]
    D -->|B| J[LLM-as-judge]
```

1. **Ingest:** document → text (OCR for scanned pages) → chunks →
   embeddings → FAISS index.
2. **Retrieve:** question → top-3 chunks by cosine similarity.
3. **Generate:** fixed system prompt, temperature 0 → answer.
4. **Verify:** answer split into sentences; each sentence scored against
   every retrieved chunk.
5. **Present:** sentences coloured green/red with trust score, source
   passages and per-sentence verdicts.

See [`docs/architecture.md`](docs/architecture.md) for design choices,
[`docs/api.md`](docs/api.md) for the programming interface, and
[`docs/evaluation.md`](docs/evaluation.md) for the evaluation protocol.

## Installation

Requirements: Python 3.11/3.12 and [Ollama](https://ollama.com).

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

# 2. Install Python packages
pip install -r requirements.txt

# 3. Pull the local LLM models
ollama pull llama3.2:1b       # answer generation
ollama pull qwen2.5:3b        # LLM-as-judge detector
```

The embedding and NLI models are downloaded automatically on first use.

## ▶Run the demo

```bash
streamlit run frontend/app.py
```

Open <http://localhost:8501>, then:

1. **Upload** a PDF, DOCX or PPTX document (scanned PDFs are OCR-read).
2. **Choose a detector** in the sidebar (NLI is selected by default;
   adjust the threshold or judge model if you like).
3. **Ask a question** and click **Generate & Verify Answer**.
4. Read the **green/red answer**, trust score, source passages and
   per-sentence verdicts.

> ⏳ The first upload and first question are slower because the embedding,
> NLI and Ollama models load into memory once. After that, responses are
> much faster.

## Reproduce the evaluation

```bash
# Dataset CSV columns: sentence, gold, passages (chunks separated by " ||| ")
python eval/run_evaluation.py --detector nli       --dataset data/test_set.csv
python eval/run_evaluation.py --detector llm_judge --dataset data/test_set.csv
```

Results are appended to `eval/results/results.csv` (one row per experiment:
date, detector, dataset, precision, recall, F1, AUROC, mean latency).
Labelling rules and the validation/test protocol are fixed in
[`docs/evaluation.md`](docs/evaluation.md): a sentence is *supported* only
if its meaning is found in, or directly inferred from, the retrieved
passages — a sentence that is true in the real world but absent from the
passages counts as *unsupported*, because this project measures
**faithfulness to sources**, not world truth.

## Repository structure

| Path | Content |
|------|---------|
| `backend/` | RAG pipeline, multi-format document loader (PDF/DOCX/PPTX/OCR), chunker, embedder, generator, detectors |
| `frontend/` | Streamlit web interface (`app.py`) |
| `eval/` | Evaluation script, labelling template, result CSVs |
| `data/` | Sample documents and labelled test sets (not committed if copyrighted) |
| `docs/` | Architecture, API, evaluation and decision-log documents |
| `test_*.py` | Manual demonstration scripts for the detectors and pipeline |

## Limitations

- English documents only; sentence-level faithfulness to the *provided
  sources*, not general world truth.
- Small free models are weak: the 1B generator can produce poor answers
  and the 1B judge is unreliable (documented as a failed baseline).
- OCR quality depends on scan quality; very small or blurry text may be
  recognised with errors.
- One document at a time; the FAISS index lives in memory for the session.
- The tool reduces risk but **cannot guarantee** an answer is correct —
  always check red sentences against the sources.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Page is slow to open / first answer is slow | Normal cold start: models load once, then are cached. Warm up with one upload + question. |
| `ConnectionError` when asking a question | Ollama is not running. Start it (`ollama serve`) and pull the models (see Installation). |
| "No text could be extracted" | The PDF may be scanned images without OCR installed: `pip install rapidocr-onnxruntime PyMuPDF Pillow`. |
| Legacy `.ppt` upload is rejected | Open it in PowerPoint and save as `.pptx`, then upload again. |
| Judge verdicts look wrong with `llama3.2:1b` | Expected — use `qwen2.5:3b` (see Key experimental findings). |

## License and data

All models and libraries are free/open source. Documents processed must be
ones you are allowed to use; copyrighted files are not uploaded to this
repository (see `.gitignore`).
