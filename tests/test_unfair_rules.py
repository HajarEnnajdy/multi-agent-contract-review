"""Tests des règles du classifieur de clauses abusives (UNFAIR-ToS), sans LLM."""
import os
import sys
from pathlib import Path

os.environ["LLM_BACKEND"] = "none"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from projet44.tools.unfair_classifier import classify, classify_rules  # noqa: E402

EXAMPLES = [
    ("We may terminate or suspend your account at any time without prior notice.", ["Unilateral termination"]),
    ("We reserve the right to change these Terms at any time.", ["Unilateral change"]),
    ("In no event shall we be liable for any indirect or consequential damages.", ["Limitation of liability"]),
    ("By using the Service you agree to be bound by these Terms.", ["Contract by using"]),
    ("These Terms are governed by the laws of the State of California.", ["Choice of law"]),
    ("Any dispute shall be brought exclusively before the courts of San Francisco.", ["Jurisdiction"]),
    ("Any dispute will be resolved by binding arbitration.", ["Arbitration"]),
    ("We may remove any content you post at our sole discretion.", ["Content removal"]),
    ("You can contact our support team by email.", []),
]


def test_rules_on_typical_sentences():
    for text, expected in EXAMPLES:
        assert classify_rules(text) == expected, text


def test_auto_mode_without_llm_uses_rules():
    assert classify("Any dispute will be resolved by binding arbitration.") == ["Arbitration"]


def test_clf_mode_falls_back_to_rules_without_model(monkeypatch):
    from projet44.tools import unfair_ml
    monkeypatch.setattr(unfair_ml, "available", lambda: False)
    assert classify("Any dispute will be resolved by binding arbitration.", mode="clf") == ["Arbitration"]
    assert classify("Any dispute will be resolved by binding arbitration.", mode="hybride") == ["Arbitration"]
