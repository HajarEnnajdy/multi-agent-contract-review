"""Agent 5 — Critique / Vérificateur : contrôle chaque suggestion et renvoie au Rédacteur si besoin.

Contrôles déterministes (toujours actifs) :
  1. la suggestion est différente de l'original ;
  2. les références citées existent bien dans les références récupérées ;
  3. aucun chiffre inventé (tout nombre doit venir de l'original ou être un espace réservé) ;
  4. le déséquilibre diminue : on repasse la suggestion dans les règles du Détecteur.
Contrôle LLM (optionnel) : fidélité à l'objet de la clause.
"""
import re

from pydantic import BaseModel

from ..llm import ask_structured, llm_enabled
from ..schemas import Critique
from ..state import ContractState
from ..tools.rules import apply_rules

NUM = re.compile(r"\b\d+(?:[.,]\d+)?\b")

SYSTEM = (
    "You check a proposed rewrite of a contract clause. Answer ok=true only if the rewrite keeps the "
    "business purpose of the original, is more balanced, and does not add obligations unrelated to the clause. "
    "problems: short list in French."
)


class _Judge(BaseModel):
    ok: bool
    problems: list[str] = []


def critic_node(state: ContractState) -> dict:
    critiques = dict(state.get("critiques", {}))
    by_id = {c.id: c for c in state["clauses"]}
    for cid, s in state.get("suggestions", {}).items():
        if critiques.get(cid) and critiques[cid].status == "ok":
            continue
        problems = []
        if s.proposed.strip() == s.original.strip():
            problems.append("La suggestion est identique à l'original.")
        comp = state.get("comparisons", {}).get(cid)
        known = {r.id for r in comp.references} if comp else set()
        fake = [r for r in s.reference_ids if r not in known]
        if fake:
            problems.append(f"Références inexistantes citées : {fake}")
        invented = set(NUM.findall(s.proposed)) - set(NUM.findall(s.original))
        if invented:
            problems.append(f"Chiffres absents de l'original : {sorted(invented)} -> utiliser des espaces réservés.")
        cat = by_id[cid].category
        _, _, old = apply_rules(cat, s.original)
        _, _, new = apply_rules(cat, s.proposed)
        if old > 0 and new >= old:
            problems.append(f"Le déséquilibre ne diminue pas (score règles {old} -> {new}).")
        if not problems and llm_enabled():
            res = ask_structured(SYSTEM, f"Original:\n{s.original}\n\nRewrite:\n{s.proposed}", _Judge)
            if res and not res.ok:
                problems.extend(res.problems or ["Rejeté par le juge LLM."])
        critiques[cid] = Critique(clause_id=cid, status="ok" if not problems else "a_corriger", problems=problems)

    n_bad = sum(c.status != "ok" for c in critiques.values())
    log = state.get("log", []) + [f"Vérificateur : {n_bad} suggestion(s) à corriger"]
    return {"critiques": critiques, "log": log}
