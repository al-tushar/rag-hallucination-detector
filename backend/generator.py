"""Answer generation through a local Ollama model (free, offline)."""
import requests

SYSTEM_PROMPT = (
    "You are a careful question-answering system. Answer the question "
    "using ONLY the information in the provided context passages. "
    "If the context does not contain the answer, say so. "
    "Do not add any information that is not in the context."
)


def generate_answer(question: str, passages: list[str],
                    model: str = "llama3.2:1b",
                    ollama_url: str = "http://localhost:11434/api/generate") -> str:
    context = "\n---\n".join(passages)
    prompt = f"Context passages:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    resp = requests.post(ollama_url, json={
        "model": model,
        "prompt": prompt,
        "system": SYSTEM_PROMPT,
        "stream": False,
        "options": {"temperature": 0.0},
    }, timeout=300)
    resp.raise_for_status()
    return resp.json()["response"].strip()
