"""Étape 3 : construire la base vectorielle Chroma à partir du clausier.

Lancement : python scripts/03_build_index.py
(la première fois, le modèle d'embeddings est téléchargé depuis Hugging Face)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from projet44 import config  # noqa: E402
from projet44.tools import vector_store  # noqa: E402

if __name__ == "__main__":
    n = vector_store.build_index(config.PROCESSED_DIR / "clausier.jsonl")
    print(f"{n} clauses indexées dans {config.CHROMA_DIR}")
    q = "Either party may terminate this Agreement at any time upon thirty days written notice."
    for r in vector_store.search(q, "Termination For Convenience"):
        print(f"  {r.score:.3f}  {r.id}\n         {r.text[:120]}...")
