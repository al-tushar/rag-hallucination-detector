"""Split a long document into overlapping character chunks."""

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Sliding-window chunking. Sizes follow the project plan (Section 7.2)."""
    text = " ".join(text.split())          # normalise whitespace
    chunks, start = [], 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks
