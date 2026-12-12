"""Tests des métriques de recherche du Comparateur (sans index ni modèle)."""
import os
import sys
from pathlib import Path

os.environ["LLM_BACKEND"] = "none"

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from eval_comparator import rank_metrics  # noqa: E402


def test_rank_metrics():
    m = rank_metrics("Insurance", ["Insurance", "Audit Rights", "Insurance", "Governing Law"])
    assert m == {"hit1": 1.0, "p3": 2 / 3, "hit3": 1.0, "mrr": 1.0}
    m = rank_metrics("Insurance", ["Audit Rights", "Governing Law", "Insurance"])
    assert m["hit1"] == 0.0 and m["hit3"] == 1.0 and abs(m["mrr"] - 1 / 3) < 1e-9
    m = rank_metrics("Insurance", ["Audit Rights"] * 10)
    assert m == {"hit1": 0.0, "p3": 0.0, "hit3": 0.0, "mrr": 0.0}
