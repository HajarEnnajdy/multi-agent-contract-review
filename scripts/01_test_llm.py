"""Étape 1 : vérifier que Ollama répond et que la sortie structurée (Pydantic) fonctionne.

Lancement : python scripts/01_test_llm.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pydantic import BaseModel  # noqa: E402

from projet44 import config  # noqa: E402
from projet44.llm import ask_structured  # noqa: E402


class Answer(BaseModel):
    category: str
    one_sided: bool
    explanation: str


CLAUSE = ("Licensor may terminate this Agreement at any time, for any reason, upon written notice. "
          "Licensee may terminate only for material breach by Licensor.")

if __name__ == "__main__":
    print(f"Backend = {config.LLM_BACKEND}, modèle = {config.OLLAMA_MODEL}")
    res = ask_structured("You analyse contract clauses. Answer in JSON.",
                         f"What kind of clause is this, and is it one-sided?\n\n{CLAUSE}", Answer)
    if res is None:
        print("ÉCHEC : pas de réponse valide. Vérifie que `ollama serve` tourne et que le modèle est téléchargé.")
        sys.exit(1)
    print(res.model_dump_json(indent=2))
    print("OK : le LLM répond avec une sortie structurée.")
