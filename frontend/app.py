"""Streamlit demo: upload a PDF, ask a question, see colour-coded verification."""
import html
import sys
from pathlib import Path

import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                    # repo root

from backend.pipeline import RAGPipeline          # noqa: E402
from backend.detectors import NLIDetector, LLMJudgeDetector  # noqa: E402

st.set_page_config(page_title="RAG Hallucination Detector", layout="wide")
st.title("RAG Hallucination Detector")
st.caption("Green = supported by sources | Red = NOT supported (possible hallucination)")


# Heavy objects are created once and reused across Streamlit reruns.
@st.cache_resource
def get_pipeline():
    return RAGPipeline()


@st.cache_resource
def get_nli_detector():
    return NLIDetector()


@st.cache_resource
def get_llm_judge(model: str):
    return LLMJudgeDetector(model=model)


with st.sidebar:
    st.header("Settings")
    detector_choice = st.selectbox("Detector", ["None", "NLI (DeBERTa)", "LLM-as-judge (Ollama)"])
    threshold = 0.5
    judge_model = "qwen2.5:3b"
    if detector_choice.startswith("NLI"):
        threshold = st.slider("NLI threshold", 0.0, 1.0, 0.5, 0.05)
    elif detector_choice.startswith("LLM"):
        judge_model = st.selectbox("Judge model", ["qwen2.5:3b", "llama3.2:1b"])
    st.info("This tool reduces risk but cannot guarantee correctness.", icon="⚠️")

pipeline = get_pipeline()

uploaded = st.file_uploader("Upload a PDF document", type=["pdf"])
indexed = False
if uploaded is not None:
    data = uploaded.getvalue()
    file_id = (uploaded.name, len(data))
    # Index only when a new file arrives (Streamlit reruns this script on every input).
    if st.session_state.get("indexed_file") != file_id:
        tmp = ROOT / "data" / "tmp_upload.pdf"
        tmp.parent.mkdir(exist_ok=True)
        tmp.write_bytes(data)
        try:
            with st.spinner("Indexing document..."):
                st.session_state["n_chunks"] = pipeline.ingest_pdf(str(tmp))
            st.session_state["indexed_file"] = file_id
        except ValueError as e:
            st.session_state.pop("indexed_file", None)
            st.error(str(e))
    if st.session_state.get("indexed_file") == file_id:
        indexed = True
        st.success(f"Indexed {st.session_state['n_chunks']} chunks.")

question = st.text_input("Ask a question about the document")
if question and indexed:
    if detector_choice.startswith("NLI"):
        detector = get_nli_detector()
        detector.threshold = threshold
    elif detector_choice.startswith("LLM"):
        detector = get_llm_judge(judge_model)
    else:
        detector = None

    try:
        with st.spinner("Generating and verifying..."):
            result = pipeline.answer(question, detector=detector)
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach Ollama. Start it (open the Ollama app or run `ollama serve`) "
                 "and make sure the model is pulled, e.g. `ollama pull llama3.2:1b`.")
        st.stop()

    # Colour-coded answer. Sentences are HTML-escaped because the text comes from an LLM.
    if result["verdicts"]:
        parts = []
        for v in result["verdicts"]:
            ok = v.label == "supported"
            color, bg = ("#1a7f37", "#e6f4ea") if ok else ("#c0392b", "#fdecea")
            parts.append(f'<span style="background:{bg};color:{color};padding:2px 4px;'
                         f'border-radius:4px" title="confidence {v.score:.2f}">'
                         f'{html.escape(v.sentence)}</span>')
        st.markdown(" ".join(parts), unsafe_allow_html=True)
    else:
        st.write(result["answer"])

    c1, c2 = st.columns(2)
    c1.metric("Generation time", f"{result['latency']['generation_s']:.1f}s")
    c2.metric("Detection time", f"{result['latency']['detection_s']:.1f}s")

    with st.expander("View retrieved source passages"):
        for i, p in enumerate(result["passages"], 1):
            st.markdown(f"**Passage {i}**\n\n{p}")

    if result["verdicts"]:
        with st.expander("Per-sentence verdicts"):
            for v in result["verdicts"]:
                icon = "✅" if v.label == "supported" else "❌"
                st.write(f"{icon} {v.sentence} — `{v.label}` (score {v.score:.2f}) {v.reason}")
