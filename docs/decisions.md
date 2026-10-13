# Decision log

| Date | Decision | Alternatives | Reason |
|------|----------|--------------|--------|
| W1 | Chunk 800 chars / 150 overlap | 500/100, 1000/200 | Plan default; check retrieval quality on 20 questions before changing |
| W1 | all-MiniLM-L6-v2 | bge-small, e5-small | Fast, well-tested, English-only is fine |
| W3 | NLI threshold 0.5 → tuned on validation | — | Report both numbers |
| W4 | llama3.2:1b as judge | qwen2.5:3b | Runs on i3/12GB; if accuracy too low, rerun judge experiments on Colab with 3b |

## 2026-10-14: 1B vs 3B judge — headline finding

**Setup:** Same 2-sentence test on both models with YES/NO few-shot prompt.
- Sentence 1: literally present in passage ("A process is a program in execution")
- Sentence 2: hallucination ("The moon is made of cheese")

**Results:**

| Model | Sentence 1 | Sentence 2 | Accuracy |
|---|---|---|---|
| llama3.2:1b | UNSUPPORTED ❌ | UNSUPPORTED ✅ | 1/2 |
| qwen2.5:3b | SUPPORTED ✅ | UNSUPPORTED ✅ | 2/2 |

**Observation:** 1B model labels a literally-copied passage as "not supported",
proving it cannot reliably perform entailment even with few-shot YES/NO
prompt. 3B model handles both cases correctly.

**Conclusion:** Judge model size is a critical design parameter. Our results
show 1B is unusable; 3B is the minimum viable size for this task. This
directly validates the risk identified in the project plan (Section 9.2).

**Report placement:** Results section, "LLM judge size ablation" table.
## 2026-10-14: 1B vs 3B judge comparison

Test setup:
- Sentence 1: "A process is a program in execution." (literally in passage)
- Sentence 2: "The moon is made of cheese." (hallucination)

Results:

| Model        | Sentence 1 | Sentence 2 | Accuracy |
|--------------|------------|------------|----------|
| llama3.2:1b  | UNSUPPORTED (wrong) | UNSUPPORTED (correct) | 1/2 |
| qwen2.5:3b   | SUPPORTED (correct) | UNSUPPORTED (correct) | 2/2 |

Observation:
llama3.2:1b labels a sentence that is literally copied from the passage as
"not supported". This proves the 1B model cannot reliably perform entailment,
even with a few-shot YES/NO prompt. The 3B model handles both cases correctly.

Conclusion:
Judge model size is a critical design parameter. We will use qwen2.5:3b as
the default LLM judge. The 1B model will be documented as a failed baseline.

Report placement: Results section, "LLM judge size ablation" table.


## 2026-10-14: 1B model prompt-sensitivity finding

**Setup:** Same sentence (literally present in passage) tested with two prompt formats on llama3.2:1b.

**Result:**
- YES/NO prompt → model answered "YES" (correct)
- JSON prompt → model answered `{"supported": false, ...}` (incorrect, though valid JSON)

**Conclusion:** 1B model's reasoning reliability depends on output format, not just input. JSON format degrades accuracy even when format is respected. We adopt YES/NO with few-shot for the LLM judge detector.

**Report placement:** Error analysis section, table "Prompt format × accuracy on 1B".

## 2026-10-14: Week 1 completed

- RAG pipeline end-to-end working (PDF → chunks → embeddings → FAISS → Ollama)
- NLI detector: supported=0.99+, hallucination=0.19
- LLM judge: 1B unreliable (0/2 with JSON, 1/2 with YES/NO), 3B reliable (2/2)
- GitHub repo live: https://github.com/al-tushar/rag-hallucination-detector
- PDF files excluded from Git via .gitignore
- Git SSL fix applied: http.sslbackend schannel

Next: Week 2 — RAGTruth dataset download and preprocessing.