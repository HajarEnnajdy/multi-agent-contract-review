"""Tests des petites fonctions de l'évaluation du Rédacteur (sans LLM ni données)."""
import os
import sys
from pathlib import Path

os.environ["LLM_BACKEND"] = "none"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from eval_drafter import PLACEHOLDER, problem_kind  # noqa: E402


def test_problem_kind():
    assert problem_kind("La suggestion est identique à l'original.") == "identique à l'original"
    assert problem_kind("Chiffres absents de l'original : ['30']") == "chiffres inventés"
    assert problem_kind("Le déséquilibre ne diminue pas (score règles 2 -> 2).") == "déséquilibre non réduit"
    assert problem_kind("La clause perd son objet.") == "rejet du juge LLM"


def test_placeholders():
    assert len(PLACEHOLDER.findall("within [NUMBER] days, up to [AMOUNT]")) == 2
    assert not PLACEHOLDER.findall("within thirty (30) days")
