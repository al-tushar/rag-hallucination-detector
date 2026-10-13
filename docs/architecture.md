# Architecture

## Component diagram

```mermaid
flowchart LR
    UI[Streamlit app] --> P[RAGPipeline]
    P --> L[pypdf loader]
    P --> C[Chunker 800 chars / 150 overlap]
    P --> E[all-MiniLM-L6-v2 embedder]
    E --> F[(FAISS index)]
    P --> G[Ollama llama3.2:1b generator]
    P --> D{Detector}
    D -->|A| N[DeBERTa-v3 NLI]
    D -->|B| J[LLM-as-judge prompt]
```

## Data flow

1. **Ingest**: PDF → text → chunks → embeddings → FAISS index.
2. **Retrieve**: question → top-k chunks by cosine similarity.
3. **Generate**: fixed system prompt, temperature 0 → answer.
4. **Verify**: answer split into sentences; each sentence scored against every
   retrieved chunk.
5. **Present**: sentences coloured green/red; source passages shown in an expander.

## Key design choices

| Choice | Why |
|--------|-----|
| Common `Detector` interface | Fair comparison, easy to add Detector C later |
| 800-char chunks, 150 overlap | Plan §7.2; balances retrieval quality vs. NLI 512-token limit |
| `IndexFlatIP` on normalised vectors | Simplest correct FAISS usage; cosine = inner product when normalised |
| Max entailment across chunks | A sentence may be supported by one chunk only |
| Threshold tuned on validation split | Prevents test-set bias (see `docs/evaluation.md`) |
| LLM judge temperature 0, prompt fixed | Repeatable results; prompt documented in report |
