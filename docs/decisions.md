# Decision log

| Date | Decision | Alternatives | Reason |
|------|----------|--------------|--------|
| W1 | Chunk 800 chars / 150 overlap | 500/100, 1000/200 | Plan default; check retrieval quality on 20 questions before changing |
| W1 | all-MiniLM-L6-v2 | bge-small, e5-small | Fast, well-tested, English-only is fine |
| W3 | NLI threshold 0.5 -> tuned on validation | — | Report both numbers |
| W4 | Judge model: llama3.2:1b first, qwen2.5:3b as default after a smoke test | qwen2.5:3b only | Runs on i3/12GB; **confirm on the labelled set** (see below) |

## 2026-10-14: 1B vs 3B judge — preliminary observation (n = 2 sentences)

**Setup:** the same two sentences on both models, YES/NO few-shot prompt.
- Sentence 1: literally present in the passage ("A process is a program in execution.")
- Sentence 2: hallucination ("The moon is made of cheese.")

| Model | Sentence 1 | Sentence 2 | Accuracy |
|---|---|---|---|
| llama3.2:1b | UNSUPPORTED (wrong) | UNSUPPORTED (correct) | 1/2 |
| qwen2.5:3b | SUPPORTED (correct) | UNSUPPORTED (correct) | 2/2 |

**Observation:** the 1B model labelled a sentence copied from the passage as unsupported;
the 3B model got both right.

**Status: anecdote, not a result.** Two sentences cannot show that 1B is "unusable" or that 3B
is "the minimum viable size". We use qwen2.5:3b as the default judge *for now*. The claim
goes into the report only after both models are run on the full labelled set with
`eval/run_evaluation.py --detector llm_judge --model <name>` and compared on
precision/recall/F1 (same split, same prompt).

**Report placement:** Results section, "LLM judge size ablation" table (numbers from the
labelled set, not from this smoke test).

## 2026-10-14: 1B prompt-format observation (n = 1 sentence)

**Setup:** one sentence that is literally present in the passage, two prompt formats, llama3.2:1b.
- YES/NO prompt -> "YES" (correct)
- JSON prompt -> `{"supported": false, ...}` (incorrect, though valid JSON)

**Decision:** use YES/NO with few-shot for the LLM judge (cheaper to parse, worked in the
smoke test).

**Status:** n = 1. To report "prompt format x accuracy" as a finding, run both prompts on
the labelled set. Until then it only explains why the code uses YES/NO.

## 2026-10-14: Week 1 completed

- RAG pipeline end-to-end working (PDF -> chunks -> embeddings -> FAISS -> Ollama)
- NLI detector smoke test: supported sentences 0.99+, hallucination 0.19
- LLM judge smoke test: 1B 1/2 (YES/NO) and 0/2 (JSON); 3B 2/2 (see caveats above)
- GitHub repo live: https://github.com/al-tushar/rag-hallucination-detector
- PDF files excluded from Git via .gitignore
- Git SSL fix applied: http.sslbackend schannel

## 2026-11-04: Code review fixes

| Problem found | Fix |
|---|---|
| AUROC inverted: the score was P(supported) but the positive class is "unsupported" | Use `1 - P(supported)`; regression test `test_perfect_detector_gets_auroc_1` (it fails if the bug returns) |
| `python eval/run_evaluation.py` could not import `backend` | Script adds the repo root to `sys.path` |
| Dataset columns did not match `label_template.csv` | One documented format (`sentence, passages, gold, split`); alias `answer_sentence`; clear errors for bad files |
| No CLI control of threshold / judge model; results did not record them | `--threshold`, `--model`, `--split`; recorded in the results CSV |
| Judge failures (Ollama down, unparseable) silently counted as "unsupported" | Counted in `n_errors` and printed as a warning |
| Default judge in code (1B) differed from the decision log (3B) | Default is qwen2.5:3b |
| Pointless judge retries on unparseable output (temperature 0) | Retry only network/server errors |
| `search()` with k > number of chunks returned `chunks[-1]` | `k` is capped, `-1` ids are dropped; empty documents raise a clear error |
| Streamlit: `read_bytes` on the upload; re-indexing and model reload on every rerun; LLM text rendered as raw HTML | `getvalue()`, `st.session_state` and `st.cache_resource`, `html.escape`; friendly error when Ollama is not running |
| Docs out of date (JSON judge, inverted threshold rule, duplicate section) | Updated; duplicate removed |
