"""Agent 3 — Détecteur-Déséquilibres : approche hybride règles + LLM.

Les règles donnent un score traçable ; le LLM ajoute l'analyse fine et l'explication.
Le niveau final est le plus élevé des deux (choix prudent : mieux vaut un faux positif
signalé à l'humain qu'un vrai risque manqué).
"""
from typing import Literal, Optional

from pydantic import BaseModel

from .. import config
from ..llm import ask_structured, llm_enabled
from ..schemas import RiskAssessment
from ..state import ContractState
from ..tools.rules import apply_rules, level_from_score

ORDER = {"faible": 0, "moyen": 1, "eleve": 2}

SYSTEM = (
    "You assess whether a contract clause creates a significant imbalance between the parties. "
    "Imbalance types: unilateral_termination, unilateral_change, limitation_of_liability, "
    "unlimited_liability, non_compete, exclusivity, ip_assignment, penalty, auto_renewal, "
    "jurisdiction, choice_of_law, arbitration, asymmetry. "
    "level: 'faible', 'moyen' or 'eleve'. favored_party: the party that benefits, or null. "
    "justification: 1-3 sentences in French."
)


class _Risk(BaseModel):
    level: Literal["faible", "moyen", "eleve"]
    imbalance_types: list[str] = []
    favored_party: Optional[str] = None
    justification: str


def deviation_is_high(comp) -> bool:
    """La clause s'éloigne-t-elle nettement des clauses standards ? Le seuil dépend de qui a calculé l'écart."""
    if comp.method == "none":          # pas de référence : l'écart 0,5 par défaut ne veut rien dire
        return False
    seuil = config.DEVIATION_THRESHOLD_LLM if comp.method == "llm" else config.DEVIATION_THRESHOLD_RAG
    return comp.deviation > seuil


def detector_node(state: ContractState) -> dict:
    risks: dict[str, RiskAssessment] = {}
    for cl in state["clauses"]:
        triggered, types, score = apply_rules(cl.category, cl.text)
        comp = state.get("comparisons", {}).get(cl.id)
        if comp and score > 0 and deviation_is_high(comp):
            score += 1
        level = level_from_score(score)
        justification = ("Règles déclenchées : " + ", ".join(triggered)) if triggered else "Aucune règle de déséquilibre déclenchée."
        favored = None

        if llm_enabled():
            diffs = "; ".join(comp.differences) if comp else ""
            user = (f"Category: {cl.category}\nClause:\n{cl.text}\n\n"
                    f"Rules triggered: {triggered or 'none'}\nDifferences with standards: {diffs or 'n/a'}")
            res = ask_structured(SYSTEM, user, _Risk)
            if res:
                if ORDER[res.level] > ORDER[level]:
                    level = res.level
                types = sorted(set(types) | set(res.imbalance_types))
                favored, justification = res.favored_party, res.justification

        risks[cl.id] = RiskAssessment(clause_id=cl.id, level=level, imbalance_types=types,
                                      favored_party=favored, justification=justification,
                                      rules_triggered=triggered)
    n = sum(r.level != "faible" for r in risks.values())
    log = state.get("log", []) + [f"Détecteur : {n} clauses à risque moyen/élevé"]
    return {"risks": risks, "log": log}
