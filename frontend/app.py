"""Streamlit demo: upload a PDF, ask a question, see colour-coded verification.

Upgraded UI (SDSS documentation version):
- Hero header, step cards and feature cards instead of a plain page
- NLI detector selected by default, judge model selectable (3B default)
- Trust score, supported/unsupported counts and per-sentence verdict cards
- Document is indexed once per file (hash check), detectors are cached
- Answer text is HTML-escaped before colour highlighting
"""
import hashlib
import html
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # repo root

# NOTE: backend imports are deliberately lazy (inside the functions below).
# Importing the pipeline/detectors loads torch + transformers and the
# embedding model, which made the page take a long time to appear.

st.set_page_config(
    page_title="RAG Hallucination Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------- styling
st.markdown(
    """
    <style>
      .block-container { padding-top: 1.2rem; max-width: 1250px; }
      [data-testid="stToolbar"] { visibility: hidden; }
      .hero {
        background: linear-gradient(120deg, #17365d 0%, #24507d 55%, #1a7f37 130%);
        border-radius: 18px; padding: 30px 34px; color: #ffffff;
        box-shadow: 0 8px 24px rgba(23,54,93,.25); margin-bottom: 18px;
      }
      .hero h1 { margin: 0 0 6px 0; font-size: 2.35rem; color: #ffffff; }
      .hero p  { margin: 0; font-size: 1.05rem; opacity: .92; }
      .badge {
        display: inline-block; background: rgba(255,255,255,.16);
        border: 1px solid rgba(255,255,255,.45); border-radius: 999px;
        padding: 3px 12px; margin: 12px 6px 0 0; font-size: .85rem;
      }
      .card {
        background: rgba(127,150,180,.10); border: 1px solid rgba(127,150,180,.35);
        border-radius: 14px; padding: 16px 18px; height: 100%;
      }
      .card h3 { margin: 0 0 6px 0; font-size: 1.08rem; }
      .card p  { margin: 0; opacity: .88; font-size: .95rem; }
      .step-num {
        display: inline-block; width: 30px; height: 30px; line-height: 30px;
        text-align: center; border-radius: 50%; background: #24507d;
        color: #fff; font-weight: 700; margin-bottom: 8px;
      }
      .answer-box {
        background: rgba(127,150,180,.08); border: 1px solid rgba(127,150,180,.35);
        border-radius: 14px; padding: 18px 20px; font-size: 1.06rem;
        line-height: 1.85; margin: 8px 0 14px 0;
      }
      .sent-ok  { background:#e6f4ea; color:#145c2a; padding:2px 6px; border-radius:6px; }
      .sent-bad { background:#fdecea; color:#8f1d12; padding:2px 6px; border-radius:6px; }
      .legend { font-size: .95rem; margin: 4px 0 10px 0; }
      .footer { text-align:center; opacity:.65; font-size:.88rem; margin-top:26px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## 🔍 Detector Settings")
    detector_choice = st.radio(
        "Verification method",
        ["NLI (DeBERTa)", "LLM-as-judge (Ollama)", "None"],
        index=0,
        help="NLI scores entailment against the sources. "
             "LLM-as-judge asks a local model YES/NO for each sentence.",
    )
    threshold = 0.5
    judge_model = "qwen2.5:3b"
    if detector_choice.startswith("NLI"):
        threshold = st.slider(
            "NLI threshold", 0.0, 1.0, 0.5, 0.05,
            help="A sentence is supported when its entailment score "
                 "is at least this value.",
        )
        st.caption("Detector A · MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    elif detector_choice.startswith("LLM"):
        judge_model = st.selectbox(
            "Judge model",
            ["qwen2.5:3b", "llama3.2:1b"],
            index=0,
            help="3B is the minimum viable judge size found in our "
                 "experiments; the 1B judge was unreliable.",
        )
        st.caption("Detector B · fixed YES/NO few-shot prompt, temperature 0")

    st.divider()
    with st.expander("ℹ️ How it works"):
        st.markdown(
            "1. **Upload** a PDF, DOCX or PPTX — it is chunked (800 chars, 150 overlap), "
            "embedded and indexed in FAISS.\n"
            "2. **Ask** a question — the top-3 passages are retrieved and a "
            "local LLM answers from those passages only.\n"
            "3. **Verify** — every answer sentence is checked against the "
            "passages and coloured green or red."
        )
    st.warning(
        "This tool reduces risk but cannot guarantee correctness. "
        "Always check red sentences against the sources.",
        icon="⚠️",
    )
    st.caption("Stack: Python · pypdf · all-MiniLM-L6-v2 · FAISS · "
               "DeBERTa-v3 · Ollama · Streamlit")
    st.caption("All processing is local. No document leaves this machine.")

# ---------------------------------------------------------------- header
st.markdown(
    """
    <div class="hero">
      <h1>🔍 RAG Hallucination Detector</h1>
      <p>Ask questions about your document — then see, sentence by sentence,
         which parts of the AI answer are actually supported by the sources.</p>
      <span class="badge">🟢 Supported by sources</span>
      <span class="badge">🔴 Not supported — possible hallucination</span>
      <span class="badge">🔒 Local &amp; private</span>
      <span class="badge">⚖️ Two detectors to compare</span>
    </div>
    """,
    unsafe_allow_html=True,
)

c1, c2, c3 = st.columns(3)
for col, num, title, text in [
    (c1, "1", "📄 Upload a document",
     "PDF, DOCX or PPTX — even scanned/picture PDFs (OCR). Extracted, chunked, embedded and indexed with FAISS."),
    (c2, "2", "❓ Ask a question",
     "A local LLM answers using only the three most relevant passages."),
    (c3, "3", "✅ Verify the answer",
     "Each sentence is checked against the sources and coloured green or red."),
]:
    with col:
        st.markdown(
            f'<div class="card"><span class="step-num">{num}</span>'
            f"<h3>{title}</h3><p>{text}</p></div>",
            unsafe_allow_html=True,
        )
st.write("")

# ---------------------------------------------------------------- pipeline
@st.cache_resource(show_spinner="Loading embedding model (first time only)…")
def get_pipeline():
    from backend.pipeline import RAGPipeline
    return RAGPipeline()


@st.cache_resource(show_spinner="Loading NLI detector model (first time only)…")
def get_nli_detector(thr: float):
    from backend.detectors import NLIDetector
    return NLIDetector(threshold=thr)


@st.cache_resource
def get_judge_detector(model: str):
    from backend.detectors import LLMJudgeDetector
    return LLMJudgeDetector(model=model)

# The pipeline (and its embedding model) is created lazily, only when a
# document is uploaded or a question is asked, so the home page opens fast.
pipeline = None

# ---------------------------------------------------------------- upload
st.subheader("📄 Step 1 — Upload your document")
uploaded = st.file_uploader(
    "Upload a document (PDF, DOCX, PPTX)",
    type=["pdf", "docx", "pptx", "ppt"],
    help="Scanned or picture PDFs are read with OCR. "
         "The file is processed locally only.",
)

if uploaded:
    data = uploaded.getvalue()  # UploadedFile is a BytesIO: getvalue(), not read_bytes()
    file_hash = hashlib.sha256(data).hexdigest()
    if st.session_state.get("indexed_hash") != file_hash:
        suffix = Path(uploaded.name).suffix.lower() or ".pdf"
        tmp = Path(f"data/tmp_upload{suffix}")
        tmp.parent.mkdir(exist_ok=True)
        tmp.write_bytes(data)
        try:
            with st.spinner("Indexing document (extract/OCR → chunk → embed → FAISS)…"):
                n_chunks = get_pipeline().ingest_document(str(tmp))
        except ValueError as e:
            st.error(str(e))
            st.stop()
        st.session_state["indexed_hash"] = file_hash
        st.session_state["n_chunks"] = n_chunks
        st.session_state.pop("result", None)

    n_chunks = st.session_state.get("n_chunks", 0)
    if n_chunks == 0:
        st.error(
            "No text could be extracted from this document. If it is a scanned "
            "PDF, check that OCR is installed (rapidocr-onnxruntime)."
        )
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("📄 Document", uploaded.name)
        m2.metric("🧩 Indexed chunks", n_chunks)
        m3.metric("💾 File size", f"{len(data) / 1024:.0f} KB")
        st.success(f"✅ Indexed {n_chunks} chunks. You can ask questions now.")
else:
    st.info("👆 Upload a PDF, DOCX or PPTX to begin. A course lecture or textbook chapter "
            "is a good first test.")
    d1, d2 = st.columns(2)
    with d1:
        st.markdown(
            '<div class="card"><h3>🧠 Detector A — NLI (DeBERTa-v3)</h3>'
            "<p>Scores how strongly each source passage entails each answer "
            "sentence. In our test, a supported sentence scored above 0.99 "
            "and a hallucinated sentence scored 0.19.</p></div>",
            unsafe_allow_html=True,
        )
    with d2:
        st.markdown(
            '<div class="card"><h3>⚖️ Detector B — LLM-as-Judge</h3>'
            "<p>A local Ollama model judges each sentence YES/NO. Our "
            "experiments found a 1B judge unreliable (1/2 correct) while a "
            "3B judge was correct on both test cases (2/2).</p></div>",
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------- question
st.subheader("❓ Step 2 — Ask a question")
question = st.text_input(
    "Ask a question about the document",
    placeholder="e.g. What is the main topic of this document?",
    disabled=not uploaded,
)
ask = st.button("🚀 Generate & Verify Answer", type="primary",
                disabled=not (uploaded and question.strip()))

if ask:
    if detector_choice.startswith("NLI"):
        detector = get_nli_detector(threshold)
    elif detector_choice.startswith("LLM"):
        detector = get_judge_detector(judge_model)
    else:
        detector = None
    try:
        with st.spinner("Retrieving passages, generating and verifying…"):
            st.session_state["result"] = get_pipeline().answer(
                question.strip(), detector=detector
            )
            st.session_state["result_detector"] = detector_choice
    except Exception as e:  # e.g. Ollama not running
        st.error(
            f"Something went wrong: {e}\n\n"
            "Check that Ollama is running (`ollama serve`) and the model "
            "is pulled (`ollama pull llama3.2:1b`)."
        )

# ---------------------------------------------------------------- result
result = st.session_state.get("result")
if result:
    verdicts = result["verdicts"]
    st.subheader("✅ Step 3 — Verified answer")
    st.markdown(
        '<div class="legend">🟢 <b>Green</b> = supported by the sources &nbsp;·&nbsp; '
        '🔴 <b>Red</b> = NOT supported (possible hallucination) &nbsp;·&nbsp; '
        "hover a sentence to see its confidence score</div>",
        unsafe_allow_html=True,
    )

    if verdicts:
        n_ok = sum(1 for v in verdicts if v.label == "supported")
        n_bad = len(verdicts) - n_ok
        trust = n_ok / len(verdicts)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("🎯 Trust score", f"{trust:.0%}")
        m2.metric("🟢 Supported", n_ok)
        m3.metric("🔴 Unsupported", n_bad)
        m4.metric("⏱️ Detection time",
                  f"{result['latency']['detection_s']:.1f}s")
        st.progress(trust, text=f"{n_ok} of {len(verdicts)} sentences "
                                f"supported by the sources")
        answer_html = " ".join(
            f'<span class="{"sent-ok" if v.label == "supported" else "sent-bad"}" '
            f'title="confidence {v.score:.2f}">{html.escape(v.sentence)}</span>'
            for v in verdicts
        )
    else:
        answer_html = html.escape(result["answer"])
        st.caption("Verification is off (detector = None). Select a detector "
                   "in the sidebar to colour-check this answer.")

    st.markdown(f'<div class="answer-box">{answer_html}</div>',
                unsafe_allow_html=True)
    st.caption(f"Generation time: {result['latency']['generation_s']:.1f}s · "
               f"Detector: {st.session_state.get('result_detector', '')}")

    left, right = st.columns(2)
    with left:
        with st.expander("📚 Retrieved source passages", expanded=True):
            for i, passage in enumerate(result["passages"], 1):
                st.markdown(f"**Passage {i}**")
                st.write(passage)
                if i < len(result["passages"]):
                    st.divider()
    with right:
        if verdicts:
            with st.expander("🧾 Per-sentence verdicts", expanded=True):
                for v in verdicts:
                    icon = "✅" if v.label == "supported" else "❌"
                    st.markdown(f"{icon} **{v.label}** · score `{v.score:.2f}`"
                                + (f" · {v.reason}" if v.reason else ""))
                    st.write(v.sentence)
                    st.progress(min(max(v.score, 0.0), 1.0))

st.markdown(
    '<div class="footer">RAG Hallucination Detector · SDSS Project · '
    "Abdullah Al Tushar (202380090155) · Zhengzhou University<br>"
    "Faithfulness to the provided sources is measured — not general world truth.</div>",
    unsafe_allow_html=True,
)
