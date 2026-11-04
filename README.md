# RAG Hallucination Detector

A verification layer for Retrieval-Augmented Generation (RAG) systems. Every sentence
of an AI-generated answer is checked against the retrieved source documents and
labelled **supported** (green) or **unsupported** (red, possible hallucination).

![demo screenshot](docs/screenshot.png)

## What it does

1. Upload a PDF → text is extracted, chunked, embedded and indexed (FAISS).
2. Ask a question → the local LLM answers using only the retrieved chunks.
3. A **detector** checks each answer sentence against the retrieved passages:
   - **Detector A — NLI**: `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, max entailment
     probability across passages vs. a tuned threshold.
   - **Detector B — LLM-as-judge**: a local Ollama model replies to a fixed prompt with
     a yes/no + reason judgement.
4. The web app shows the answer with colour-coded sentences and the source passages.

Both detectors implement one common interface (`verify(answer, passages)`), so they can
be swapped and compared fairly (see `docs/architecture.md`).

## Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Install [Ollama](https://ollama.com) and pull the models:

```bash
ollama pull llama3.2:1b   # answer generator (and the 1B judge baseline)
ollama pull qwen2.5:3b    # default LLM judge
```

## Run the demo

```bash
streamlit run frontend/app.py
```

Open http://localhost:8501, upload a PDF, ask a question, pick a detector in the sidebar.

## Reproduce the evaluation

```bash
# dataset CSV columns: sentence, passages (chunks separated by " ||| "), gold, [split]
# template: eval/label_template.csv
python eval/run_evaluation.py --detector nli --dataset data/test_set.csv --threshold 0.5
python eval/run_evaluation.py --detector llm_judge --model qwen2.5:3b --dataset data/test_set.csv
```

Results are appended to `eval/results/results.csv` (one row per experiment: date,
detector, model, threshold, dataset, split, confusion counts, precision, recall, F1,
AUROC, mean latency, number of judge errors). Add `--predictions path.csv` to save every
prediction for error analysis.

## Tests

```bash
python -m unittest discover -s tests -v      # fast, needs no Ollama / GPU
python tests/manual/smoke_judge.py           # manual checks that need Ollama / models
```

## Repository structure

| Path | Content |
|------|---------|
| `backend/` | RAG pipeline, detectors, indexing |
| `frontend/` | Streamlit demo |
| `eval/` | Evaluation script, labelling template, result CSVs |
| `tests/` | Unit tests (`test_core.py`) and manual smoke scripts (`manual/`) |
| `data/` | Sample documents and labelled test sets (not committed if copyrighted) |
| `docs/` | Architecture, API, evaluation and decision-log documents |

## Limitations

- English documents only; sentence-level faithfulness to the *provided sources* (not
  general world truth).
- Small free models are weak judges; low detection quality is itself a reported finding.
- The tool reduces risk but **cannot guarantee** an answer is correct.

## License and data

All models and libraries are free/open source. Documents processed must be ones you are
allowed to use; copyrighted files are not uploaded to this repository.
