"""Tests rapides, sans LLM ni base vectorielle : lancer avec `pytest -q`."""
import os
import sys
from pathlib import Path

os.environ["LLM_BACKEND"] = "none"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langgraph.types import Command  # noqa: E402

from projet44.graph import build_graph  # noqa: E402
from projet44.ingestion.segmenter import segment  # noqa: E402
from projet44.tools.rules import apply_rules, level_from_score  # noqa: E402

CONTRACT = """DISTRIBUTION AGREEMENT

1. Definitions
In this Agreement the following terms have the meanings set out below and apply throughout the document.

2. Term
This Agreement shall automatically renew for successive one-year terms unless terminated with ninety (90) days notice.

3. Termination
Supplier may terminate this Agreement at any time, for any reason, upon written notice. Distributor may terminate only for material breach.

4. Non-Competition
Distributor shall not market any competing product anywhere in the world for five (5) years after termination.

5. Governing Law
This Agreement shall be governed by the laws of the State of New York.

6. Miscellaneous
Notices shall be sent in writing to the addresses of the parties set out above in this Agreement.
"""


def test_segment_keeps_offsets():
    secs = segment(CONTRACT)
    assert len(secs) >= 5
    for s in secs:
        assert CONTRACT[s.start:s.end] == s.text


def test_rules_detect_one_sided_termination():
    rules, types, score = apply_rules("Termination For Convenience",
                                      "Supplier may terminate this Agreement at any time, for any reason.")
    assert "asymetrie_droits" in rules and level_from_score(score) == "eleve"
    _, _, mutual = apply_rules("Termination For Convenience",
                               "Either party may terminate this Agreement for convenience upon [NUMBER] days notice.")
    assert mutual < score


def test_full_graph_with_human_interrupt():
    app = build_graph()
    cfg = {"configurable": {"thread_id": "test"}}
    res = app.invoke({"contract_id": "test", "raw_text": CONTRACT}, cfg)
    assert "__interrupt__" in res                       # le graphe s'arrête pour l'humain
    sugg = res["__interrupt__"][0].value["suggestions"]
    assert sugg
    res = app.invoke(Command(resume={s["clause_id"]: "acceptee" for s in sugg}), cfg)
    report = res["report"]
    cats = {c["clause"]["category"] for c in report["clauses"]}
    assert {"Termination For Convenience", "Non-Compete", "Governing Law"} <= cats
    assert report["n_risky"] >= 2
    for c in report["clauses"]:                          # chaque extrait existe dans le contrat
        assert CONTRACT[c["clause"]["start"]:c["clause"]["end"]].strip() == c["clause"]["text"]
