"""Tests du seuil d'écart utilisé par le Détecteur (sans LLM)."""
import os
import sys
from pathlib import Path

os.environ["LLM_BACKEND"] = "none"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from projet44.agents.detector import deviation_is_high  # noqa: E402
from projet44.schemas import Comparison  # noqa: E402


def test_threshold_depends_on_method():
    assert deviation_is_high(Comparison(clause_id="c", deviation=0.5, method="rag"))       # > 0,45
    assert not deviation_is_high(Comparison(clause_id="c", deviation=0.4, method="rag"))
    assert not deviation_is_high(Comparison(clause_id="c", deviation=0.5, method="llm"))   # < 0,6
    assert deviation_is_high(Comparison(clause_id="c", deviation=0.7, method="llm"))
    assert not deviation_is_high(Comparison(clause_id="c", deviation=0.5, method="none"))  # aucune référence
