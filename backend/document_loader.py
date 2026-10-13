"""Extract plain text from uploaded PDF files using pypdf."""
from pypdf import PdfReader


def extract_text_from_pdf(file_path: str) -> str:
    """Return the full text of a PDF as one string."""
    reader = PdfReader(file_path)
    pages = [(p.extract_text() or "") for p in reader.pages]
    return "\n".join(pages)
