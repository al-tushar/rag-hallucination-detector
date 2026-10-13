"""Streamlit demo: upload a PDF, ask a question, see colour-coded verification."""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root

from backend.pipeline import RAGPipeline
from backend.detectors import NLIDetector, LLMJudgeDetector

st.set_page_config(page_title="RAG Hallucination Detector", layout="wide")
st.title("RAG Hallucination Detector")
st.caption("Green = supported by sources | Red = NOT supported (possible hallucination)")

with st.sidebar:
    st.header("Settings")
    detector_choice = st.selectbox("Detector", ["None", "NLI (DeBERTa)", "LLM-as-judge (Ollama)"])
    threshold = st.slider("NLI threshold", 0.0, 1.0, 0.5, 0.05) if detector_choice.startswith("NLI") else 0.5
    st.info("This tool reduces risk but cannot guarantee correctness.", icon="⚠️")

@st.cache_resource
def get_pipeline():
    return RAGPipeline()

pipeline = get_pipeline()

uploaded = st.file_uploader("Upload a PDF document", type=["pdf"])
if uploaded:
    tmp = Path("data/tmp_upload.pdf")
    tmp.parent.mkdir(exist_ok=True)
    tmp.write_bytes(uploaded.read_bytes())
    with st.spinner("Indexing document..."):
        n = pipeline.ingest_pdf(str(tmp))
    st.success(f"Indexed {n} chunks.")

question = st.text_input("Ask a question about the document")
if question and uploaded:
    if detector_choice.startswith("NLI"):
        detector = NLIDetector(threshold=threshold)
    elif detector_choice.startswith("LLM"):
        detector = LLMJudgeDetector()
    else:
        detector = None

    with st.spinner("Generating and verifying..."):
        result = pipeline.answer(question, detector=detector)

    # colour-coded answer
    html = ""
    verdicts = {v.sentence: v for v in result["verdicts"]}
    import re
    remaining = result["answer"]
    for sentence, v in verdicts.items():
        color = "#1a7f37" if v.label == "supported" else "#c0392b"
        bg = "#e6f4ea" if v.label == "supported" else "#fdecea"
        html += (f'<span style="background:{bg};color:{color};padding:2px 4px;'
                 f'border-radius:4px" title="confidence {v.score:.2f}">{sentence}</span> ')
    st.markdown(html or result["answer"], unsafe_allow_html=True)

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
