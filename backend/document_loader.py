"""Extract plain text from uploaded documents.

Supported formats:
- PDF  (.pdf)  — text layer via pypdf; pages with little/no text
                 (scanned or picture pages) are rendered and read with OCR.
- Word (.docx) — paragraphs and tables via python-docx.
- PowerPoint (.pptx) — slide text, tables and speaker notes via python-pptx.
- Legacy PowerPoint (.ppt) — not readable directly; the user is asked to
                 save it as .pptx first (PowerPoint: File > Save As).

OCR uses RapidOCR (rapidocr-onnxruntime): pure pip install, no separate
Tesseract program needed on Windows. If OCR is not installed, text PDFs
still work and scanned pages simply return no text for those pages.
"""
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".ppt"}

# A PDF page with fewer characters than this is treated as a scanned /
# picture page and sent to OCR.
OCR_MIN_CHARS = 40

_ocr_engine = None  # created lazily, once


def _get_ocr_engine():
    """Return a cached RapidOCR engine, or None if OCR is unavailable."""
    global _ocr_engine
    if _ocr_engine is None:
        try:
            from rapidocr_onnxruntime import RapidOCR
            _ocr_engine = RapidOCR()
        except Exception:
            _ocr_engine = False  # remember: OCR not available
    return _ocr_engine or None


def _ocr_image_bytes(png_bytes: bytes) -> str:
    """Run OCR on one rendered page image and return the recognised text."""
    engine = _get_ocr_engine()
    if engine is None:
        return ""
    import numpy as np
    from PIL import Image
    import io

    image = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    result, _ = engine(np.array(image))
    if not result:
        return ""
    # result rows: [box, text, confidence] — keep reading order as returned
    return "\n".join(row[1] for row in result if row[1].strip())


def extract_text_from_pdf(file_path: str) -> str:
    """Return the full text of a PDF, OCR-ing scanned/picture pages."""
    from pypdf import PdfReader

    reader = PdfReader(file_path)
    page_texts = [(p.extract_text() or "").strip() for p in reader.pages]

    scanned_pages = [i for i, t in enumerate(page_texts)
                     if len(t) < OCR_MIN_CHARS]
    if scanned_pages:
        try:
            import pymupdf  # PyMuPDF, renders pages to images for OCR
        except ImportError:
            pymupdf = None
        if pymupdf is not None and _get_ocr_engine() is not None:
            with pymupdf.open(file_path) as doc:
                for i in scanned_pages:
                    page = doc[i]
                    pix = page.get_pixmap(dpi=200)
                    ocr_text = _ocr_image_bytes(pix.tobytes("png"))
                    if ocr_text.strip():
                        page_texts[i] = ocr_text.strip()
    return "\n".join(page_texts)


# --- Built-in fallbacks (no python-docx / python-pptx needed) -------------
# DOCX and PPTX files are zip archives of XML, so their text can be read
# with only the standard library. These fallbacks are used automatically
# when the optional libraries are not installed.

def _docx_text_fallback(file_path: str) -> str:
    import zipfile
    from xml.etree import ElementTree as ET
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(file_path) as z:
        root = ET.fromstring(z.read("word/document.xml"))
    parts = []
    for para in root.findall(".//w:p", ns):
        text = "".join(t.text or "" for t in para.findall(".//w:t", ns)).strip()
        if text:
            parts.append(text)
    return "\n".join(parts)


def _pptx_text_fallback(file_path: str) -> str:
    import re
    import zipfile
    from xml.etree import ElementTree as ET
    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    with zipfile.ZipFile(file_path) as z:
        slides = sorted(
            (n for n in z.namelist()
             if re.match(r"ppt/slides/slide\d+\.xml$", n)),
            key=lambda n: int(re.search(r"(\d+)", n.split("/")[-1]).group(1)),
        )
        parts = []
        for i, name in enumerate(slides, start=1):
            root = ET.fromstring(z.read(name))
            texts = [t.text.strip() for t in root.findall(".//a:t", ns)
                     if t.text and t.text.strip()]
            if texts:
                parts.append(f"Slide {i}:\n" + "\n".join(texts))
    return "\n\n".join(parts)


def extract_text_from_docx(file_path: str) -> str:
    """Return paragraphs and table text from a Word .docx file."""
    try:
        from docx import Document
    except ImportError:
        return _docx_text_fallback(file_path)

    doc = Document(file_path)
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def extract_text_from_pptx(file_path: str) -> str:
    """Return slide text, table text and speaker notes from a .pptx file."""
    try:
        from pptx import Presentation
    except ImportError:
        return _pptx_text_fallback(file_path)

    prs = Presentation(file_path)
    parts = []
    for slide_no, slide in enumerate(prs.slides, start=1):
        slide_parts = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    slide_parts.append(text)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells
                             if c.text.strip()]
                    if cells:
                        slide_parts.append(" | ".join(cells))
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                slide_parts.append(f"Notes: {notes}")
        if slide_parts:
            parts.append(f"Slide {slide_no}:\n" + "\n".join(slide_parts))
    return "\n\n".join(parts)


def extract_text(file_path: str) -> str:
    """Extract text from a supported document, chosen by file extension."""
    suffix = Path(file_path).suffix.lower()
    if suffix == ".pdf":
        return extract_text_from_pdf(file_path)
    if suffix == ".docx":
        return extract_text_from_docx(file_path)
    if suffix == ".pptx":
        return extract_text_from_pptx(file_path)
    if suffix == ".ppt":
        raise ValueError(
            "Legacy .ppt files cannot be read directly. Please open the "
            "file in PowerPoint and save it as .pptx "
            "(File > Save As > PowerPoint Presentation), then upload again."
        )
    raise ValueError(
        f"Unsupported file type '{suffix}'. "
        "Please upload a PDF, DOCX or PPTX document."
    )
