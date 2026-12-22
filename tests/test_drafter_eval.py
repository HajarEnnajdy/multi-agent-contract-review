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


def test_critic_asymmetry_and_placeholders():
    from projet44.agents.critic import asymmetry_score, bad_placeholders
    cat = "Termination For Convenience"
    assert asymmetry_score(cat, "EKR may terminate this Agreement for convenience at any time.") > 0
    assert asymmetry_score(cat, "Either Party may terminate this Agreement for convenience at any time.") == 0
    # « Uncapped Liability » se déclenche sur toute clause : ce n'est pas une asymétrie
    assert asymmetry_score("Uncapped Liability", "Neither party shall be liable for indirect damages.") == 0
    assert bad_placeholders("Section 6.13 applies.", "Section [SECTION_A] applies within [NUMBER] days.") == ["SECTION_A"]
    assert bad_placeholders("upon [***] months' notice", "upon [***] months' notice") == []


def test_critic_rejects_generic_text():
    from projet44.agents.critic import vocabulary_overlap
    original = "EKR may terminate this Agreement for convenience upon sixty days written notice to PPI."
    assert vocabulary_overlap(original, "Either Party may terminate this Agreement for convenience upon [NUMBER] days written notice to the other Party.") > 0.3
    assert vocabulary_overlap(original, "Each party's aggregate liability shall not exceed [AMOUNT].") < 0.3


def test_already_balanced_and_replaced_numbers():
    from projet44.agents.critic import already_balanced, replaced_numbers
    assert already_balanced("Cap On Liability", "In no event shall any party be liable for indirect damages.")
    assert not already_balanced("Termination For Convenience", "EKR may terminate this Agreement for convenience at any time.")
    # « mutual written agreement » ne rend pas la clause réciproque
    assert not already_balanced("Renewal Term", "as extended by the mutual written agreement of the parties, unless the Company provides 90 days' notice")
    assert replaced_numbers("no earlier than three (3) years", "no earlier than [DURATION]") == ["3"]
    assert replaced_numbers("upon thirty (30) days", "upon thirty (30) days, either party") == []
