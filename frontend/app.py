"""Streamlit demo: upload a document, ask a question, verify the answer.

Design: bento grid layout with glassmorphism (frosted-glass cards over a
gradient background). No emojis; text labels and colour coding only.

Features:
- PDF / DOCX / PPTX upload, OCR for scanned or picture PDFs
- NLI detector selected by default, judge model selectable (3B default)
- Trust score, supported/unsupported counts, per-sentence verdicts
- Lazy model loading + caching, so the home page opens fast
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
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------- styling
st.markdown(
    """
    <style>
      /* ---- page background: deep gradient with soft colour glows ---- */
      .stApp {
        background:
          radial-gradient(900px 500px at 12% -5%, rgba(56,130,246,.45), transparent 60%),
          radial-gradient(800px 480px at 92% 0%, rgba(20,184,166,.38), transparent 60%),
          radial-gradient(700px 600px at 50% 115%, rgba(139,92,246,.35), transparent 60%),
          linear-gradient(160deg, #0b1226 0%, #101a38 55%, #0a1f2e 100%);
        color: #eef2ff;
      }
      .block-container { padding-top: 1.4rem; max-width: 1280px; }
      [data-testid="stToolbar"] { visibility: hidden; }
      header[data-testid="stHeader"] { background: transparent; }

      /* ---- glassmorphism base ---- */
      .glass {
        background: rgba(255,255,255,.08);
        backdrop-filter: blur(18px) saturate(150%);
        -webkit-backdrop-filter: blur(18px) saturate(150%);
        border: 1px solid rgba(255,255,255,.18);
        border-radius: 20px;
        box-shadow: 0 12px 36px rgba(0,0,0,.35),
                    inset 0 1px 0 rgba(255,255,255,.22);
      }

      /* ---- hero ---- */
      .hero { padding: 34px 38px; margin-bottom: 18px; }
      .hero .kicker {
        letter-spacing: .22em; font-size: .78rem; font-weight: 700;
        text-transform: uppercase; color: #93c5fd; margin-bottom: 8px;
      }
      .hero h1 { margin: 0 0 8px 0; font-size: 2.5rem; line-height: 1.12; color: #ffffff; }
      .hero p { margin: 0; font-size: 1.06rem; color: rgba(238,242,255,.86); max-width: 820px; }
      .badge {
        display: inline-block; background: rgba(255,255,255,.10);
        border: 1px solid rgba(255,255,255,.28); border-radius: 999px;
        padding: 4px 14px; margin: 16px 8px 0 0; font-size: .86rem; color: #eef2ff;
      }
      .badge .dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:7px; }
      .dot-green { background:#34d399; } .dot-red { background:#f87171; }
      .dot-blue { background:#60a5fa; } .dot-teal { background:#2dd4bf; }

      /* ---- bento grid ---- */
      .bento {
        display: grid; grid-template-columns: repeat(4, 1fr);
        gap: 16px; margin-bottom: 22px;
      }
      .bento .cell { padding: 20px 22px; min-height: 132px; }
      .bento .wide { grid-column: span 2; }
      .bento .tall { grid-row: span 2; }
      @media (max-width: 900px) {
        .bento { grid-template-columns: repeat(2, 1fr); }
        .bento .wide { grid-column: span 2; }
      }
      .cell .label {
        letter-spacing: .18em; font-size: .72rem; font-weight: 700;
        text-transform: uppercase; color: #93c5fd; margin-bottom: 8px;
      }
      .cell h3 { margin: 0 0 7px 0; font-size: 1.16rem; color: #ffffff; }
      .cell p { margin: 0; font-size: .95rem; line-height: 1.55; color: rgba(238,242,255,.84); }
      .cell .big { font-size: 2rem; font-weight: 800; color: #ffffff; line-height: 1.1; }
      .step-num {
        display: inline-block; width: 30px; height: 30px; line-height: 30px;
        text-align: center; border-radius: 10px; font-weight: 800; color: #0b1226;
        background: linear-gradient(135deg, #93c5fd, #2dd4bf); margin-bottom: 10px;
      }

      /* ---- section headings + answer ---- */
      .section-title { font-size: 1.35rem; font-weight: 800; color: #ffffff; margin: 20px 0 4px 0; }
      .section-sub { color: rgba(238,242,255,.75); margin-bottom: 12px; font-size: .97rem; }
      .answer-box { padding: 20px 22px; font-size: 1.07rem; line-height: 1.9; margin: 10px 0 14px 0; }
      .sent-ok {
        background: rgba(52,211,153,.22); color: #bbf7d0;
        border: 1px solid rgba(52,211,153,.45);
        padding: 2px 7px; border-radius: 8px;
      }
      .sent-bad {
        background: rgba(248,113,113,.22); color: #fecaca;
        border: 1px solid rgba(248,113,113,.5);
        padding: 2px 7px; border-radius: 8px;
      }
      .legend { font-size: .95rem; color: rgba(238,242,255,.85); margin: 4px 0 8px 0; }
      .footer { text-align: center; color: rgba(238,242,255,.55); font-size: .88rem; margin-top: 30px; }

      /* ---- sidebar glass ---- */
      section[data-testid="stSidebar"] {
        background: rgba(13,20,44,.72);
        backdrop-filter: blur(20px) saturate(150%);
        -webkit-backdrop-filter: blur(20px) saturate(150%);
        border-right: 1px solid rgba(255,255,255,.14);
      }
      section[data-testid="stSidebar"] * { color: #eef2ff; }

      /* ---- native widgets on glass ---- */
      [data-testid="stFileUploader"] section,
      [data-testid="stTextInput"] input {
        background: rgba(255,255,255,.08) !important;
        border: 1px solid rgba(255,255,255,.2) !important;
        border-radius: 14px !important; color: #eef2ff !important;
        backdrop-filter: blur(14px);
      }
      [data-testid="stMetric"] {
        background: rgba(255,255,255,.08);
        border: 1px solid rgba(255,255,255,.16);
        border-radius: 16px; padding: 14px 16px;
        backdrop-filter: blur(16px) saturate(150%);
      }
      [data-testid="stExpander"] {
        background: rgba(255,255,255,.06);
        border: 1px solid rgba(255,255,255,.15) !important;
        border-radius: 16px !important; backdrop-filter: blur(16px);
      }
      .stButton > button {
        background: linear-gradient(120deg, #2563eb, #0d9488) !important;
        color: #ffffff !important; border: 1px solid rgba(255,255,255,.35) !important;
        border-radius: 14px !important; padding: .65rem 1.4rem !important;
        font-weight: 700 !important; box-shadow: 0 10px 26px rgba(37,99,235,.4);
      }
      .stButton > button:disabled { opacity: .45; box-shadow: none; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("## Detector Settings")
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
    with st.expander("How it works"):
        st.markdown(
            "1. **Upload** a PDF, DOCX or PPTX — it is chunked "
            "(800 chars, 150 overlap), embedded and indexed in FAISS. "
            "Scanned or picture PDFs are read with OCR.\n"
            "2. **Ask** a question — the top-3 passages are retrieved and a "
            "local LLM answers from those passages only.\n"
            "3. **Verify** — every answer sentence is checked against the "
            "passages and coloured green or red."
        )
    st.warning(
        "This tool reduces risk but cannot guarantee correctness. "
        "Always check red sentences against the sources."
    )
    st.caption("Stack: Python · pypdf · python-docx/pptx fallbacks · "
               "RapidOCR · all-MiniLM-L6-v2 · FAISS · DeBERTa-v3 · "
               "Ollama · Streamlit")
    st.caption("All processing is local. No document leaves this machine.")

# ---------------------------------------------------------------- hero
st.markdown(
    """
    <div class="glass hero">
      <div class="kicker">Retrieval-Augmented Generation · Verification Layer</div>
      <h1>RAG Hallucination Detector</h1>
      <p>Ask questions about your document, then see sentence by sentence
         which parts of the AI answer are actually supported by the sources.</p>
      <span class="badge"><span class="dot dot-green"></span>Supported by sources</span>
      <span class="badge"><span class="dot dot-red"></span>Not supported — possible hallucination</span>
      <span class="badge"><span class="dot dot-blue"></span>PDF · DOCX · PPTX · OCR</span>
      <span class="badge"><span class="dot dot-teal"></span>Local and private</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- bento
st.markdown(
    """
    <div class="bento">
      <div class="glass cell wide">
        <div class="label">Step 1</div>
        <span class="step-num">1</span>
        <h3>Upload a document</h3>
        <p>PDF, DOCX or PPTX — including scanned and picture PDFs, which are
           read automatically with OCR. The document is chunked, embedded
           and indexed with FAISS.</p>
      </div>
      <div class="glass cell">
        <div class="label">Step 2</div>
        <span class="step-num">2</span>
        <h3>Ask a question</h3>
        <p>A local LLM answers using only the three most relevant passages.</p>
      </div>
      <div class="glass cell">
        <div class="label">Step 3</div>
        <span class="step-num">3</span>
        <h3>Verify the answer</h3>
        <p>Each sentence is checked against the sources and coloured
           green or red.</p>
      </div>
      <div class="glass cell wide">
        <div class="label">Detector A — NLI</div>
        <h3>DeBERTa-v3 entailment scoring</h3>
        <p>Scores how strongly each source passage entails each answer
           sentence. In our test a supported sentence scored above 0.99
           and a hallucinated sentence scored 0.19.</p>
      </div>
      <div class="glass cell">
        <div class="label">Detector B — Judge</div>
        <div class="big">3B</div>
        <p>Minimum viable LLM judge size. The 1B judge scored 1/2; the 3B
           judge scored 2/2.</p>
      </div>
      <div class="glass cell">
        <div class="label">Retrieval</div>
        <div class="big">Top-3</div>
        <p>Passages retrieved by cosine similarity from the FAISS index
           for every question.</p>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- pipeline
@st.cache_resource(show_spinner="Loading embedding model (first time only)...")
def get_pipeline():
    from backend.pipeline import RAGPipeline
    return RAGPipeline()


@st.cache_resource(show_spinner="Loading NLI detector model (first time only)...")
def get_nli_detector(thr: float):
    from backend.detectors import NLIDetector
    return NLIDetector(threshold=thr)


@st.cache_resource
def get_judge_detector(model: str):
    from backend.detectors import LLMJudgeDetector
    return LLMJudgeDetector(model=model)


# ---------------------------------------------------------------- upload
st.markdown('<div class="section-title">Step 1 — Upload your document</div>',
            unsafe_allow_html=True)
st.markdown('<div class="section-sub">PDF, DOCX or PPTX. Scanned and '
            'picture PDFs are read with OCR. Processing is local only.</div>',
            unsafe_allow_html=True)
uploaded = st.file_uploader(
    "Upload a document (PDF, DOCX, PPTX)",
    type=["pdf", "docx", "pptx", "ppt"],
    help="Scanned or picture PDFs are read with OCR. "
         "The file is processed locally only.",
    label_visibility="collapsed",
)

if uploaded:
    data = uploaded.getvalue()  # UploadedFile is a BytesIO: getvalue()
    file_hash = hashlib.sha256(data).hexdigest()
    if st.session_state.get("indexed_hash") != file_hash:
        suffix = Path(uploaded.name).suffix.lower() or ".pdf"
        tmp = Path(f"data/tmp_upload{suffix}")
        tmp.parent.mkdir(exist_ok=True)
        tmp.write_bytes(data)
        try:
            with st.spinner("Indexing document (extract/OCR, chunk, embed, FAISS)..."):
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
            "No text could be extracted from this document. If it is a "
            "scanned PDF, check that OCR is installed "
            "(rapidocr-onnxruntime)."
        )
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Document", uploaded.name)
        m2.metric("Indexed chunks", n_chunks)
        m3.metric("File size", f"{len(data) / 1024:.0f} KB")
        st.success(f"Indexed {n_chunks} chunks. You can ask questions now.")
else:
    st.info("Upload a PDF, DOCX or PPTX to begin. A course lecture or "
            "textbook chapter is a good first test.")

# ---------------------------------------------------------------- question
st.markdown('<div class="section-title">Step 2 — Ask a question</div>',
            unsafe_allow_html=True)
st.markdown('<div class="section-sub">The answer is generated only from '
            'the retrieved passages, then verified sentence by sentence.</div>',
            unsafe_allow_html=True)
question = st.text_input(
    "Ask a question about the document",
    placeholder="e.g. What is the main topic of this document?",
    disabled=not uploaded,
    label_visibility="collapsed",
)
ask = st.button("Generate and Verify Answer", type="primary",
                disabled=not (uploaded and question.strip()))

if ask:
    if detector_choice.startswith("NLI"):
        detector = get_nli_detector(threshold)
    elif detector_choice.startswith("LLM"):
        detector = get_judge_detector(judge_model)
    else:
        detector = None
    try:
        with st.spinner("Retrieving passages, generating and verifying..."):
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
    st.markdown('<div class="section-title">Step 3 — Verified answer</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="legend"><b>Green</b> = supported by the sources · '
        '<b>Red</b> = not supported (possible hallucination) · '
        "hover a sentence to see its confidence score</div>",
        unsafe_allow_html=True,
    )

    if verdicts:
        n_ok = sum(1 for v in verdicts if v.label == "supported")
        n_bad = len(verdicts) - n_ok
        trust = n_ok / len(verdicts)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Trust score", f"{trust:.0%}")
        m2.metric("Supported sentences", n_ok)
        m3.metric("Unsupported sentences", n_bad)
        m4.metric("Detection time",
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

    st.markdown(f'<div class="glass answer-box">{answer_html}</div>',
                unsafe_allow_html=True)
    st.caption(f"Generation time: {result['latency']['generation_s']:.1f}s · "
               f"Detector: {st.session_state.get('result_detector', '')}")

    left, right = st.columns(2)
    with left:
        with st.expander("Retrieved source passages", expanded=True):
            for i, passage in enumerate(result["passages"], 1):
                st.markdown(f"**Passage {i}**")
                st.write(passage)
                if i < len(result["passages"]):
                    st.divider()
    with right:
        if verdicts:
            with st.expander("Per-sentence verdicts", expanded=True):
                for v in verdicts:
                    st.markdown(
                        f"**{v.label.capitalize()}** · score `{v.score:.2f}`"
                        + (f" · {v.reason}" if v.reason else "")
                    )
                    st.write(v.sentence)
                    st.progress(min(max(v.score, 0.0), 1.0))

st.markdown(
    '<div class="footer">RAG Hallucination Detector · SDSS Project · '
    "Abdullah Al Tushar (202380090155) · Zhengzhou University<br>"
    "Faithfulness to the provided sources is measured — "
    "not general world truth.</div>",
    unsafe_allow_html=True,
)
