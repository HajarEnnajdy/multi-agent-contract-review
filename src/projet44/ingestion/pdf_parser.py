"""Lecture d'un contrat PDF ou TXT -> texte brut."""
from pathlib import Path


def load_contract(path: str | Path) -> str:
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        import fitz  # PyMuPDF
        with fitz.open(path) as doc:
            text = "\n".join(page.get_text("text") for page in doc)
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")
    return normalize(text)


def normalize(text: str) -> str:
    """Nettoyage minimal qui ne déplace pas trop le texte (on garde les sauts de ligne)."""
    text = text.replace("\r\n", "\n").replace(" ", " ")
    lines = [ln.rstrip() for ln in text.split("\n")]
    return "\n".join(lines).strip()
