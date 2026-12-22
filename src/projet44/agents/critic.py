"""Agent 5 — Critique / Vérificateur : contrôle chaque suggestion et renvoie au Rédacteur si besoin.

Contrôles déterministes (toujours actifs) :
  1. la suggestion est différente de l'original (sauf si le Rédacteur la juge déjà équilibrée : on vérifie
     alors qu'elle est bien réciproque) ;
  2. les références citées existent bien dans les références récupérées ;
  3. aucun chiffre inventé (tout nombre doit venir de l'original ou être un espace réservé) ;
  4. seuls les espaces réservés prévus sont utilisés ([AMOUNT], [NUMBER]...), pas [SECTION_A] ou [PARTY] ;
  5. la suggestion reprend au moins 30 % du vocabulaire de l'original (sinon c'est un texte générique qui
     a perdu l'objet de la clause : seuil choisi sur les 30 clauses de test, où les réécritures du LLM
     reprennent de 36 à 100 % du vocabulaire et les modèles fixes de 0 à 40 %) ;
  6. les chiffres convenus de l'original (durées, montants, numéros de section) ne sont pas remplacés par des
     espaces réservés ;
  7. l'ASYMÉTRIE diminue : on ne compte que les règles qui détectent un droit réservé à une seule partie.
     Les règles qui détectent seulement le SUJET (ex. « Uncapped Liability » se déclenche sur toute clause de
     cette catégorie) ne peuvent pas baisser par une réécriture : elles sont ignorées ici.
Contrôles LLM (optionnels) : fidélité à l'objet et équilibre réel, puis une question dédiée à la
« fausse réciprocité » : une obligation ajoutée à une partie a-t-elle un sens vu son rôle ?
"""
import re

from pydantic import BaseModel

from ..llm import ask_structured, llm_enabled
from ..schemas import Critique
from ..state import ContractState
from ..tools.rules import IMBALANCE_RULES, MUTUAL, ONE_SIDED_ONLY, apply_rules

NUM = re.compile(r"\b\d+(?:[.,]\d+)?\b")
PLACEHOLDER = re.compile(r"\[([A-Z][A-Z _/-]*)\]")
ALLOWED_PLACEHOLDERS = {"AMOUNT", "NUMBER", "DURATION", "PERCENTAGE", "TERRITORY", "DATE"}

# Règles qui détectent une ASYMÉTRIE (un droit réservé à une partie), et leur poids.
_WEIGHTS = {rid: w for rid, _, _, _, w in IMBALANCE_RULES}
ASYMMETRY_RULES = set(ONE_SIDED_ONLY) | {"modification_unilaterale", "asymetrie_droits"}
_WEIGHTS["asymetrie_droits"] = 2


# Formules qui montrent qu'une clause s'applique déjà aux deux parties.
# (Plus large que MUTUAL du Détecteur ; « mutual » seul est exclu : « mutual written agreement » ne rend pas
# une clause réciproque.)
RECIPROCAL = re.compile(r"\beither party\b|\beach party\b|\bneither party\b|\bany party\b|\bboth parties\b|"
                        r"\beach of the parties\b|\bthe parties hereto\b|\bone party\b.{0,80}\bthe other\b",
                        re.IGNORECASE | re.DOTALL)


def already_balanced(category: str, text: str) -> bool:
    """Clause déjà réciproque et sans asymétrie détectée : rien à réécrire."""
    return bool(RECIPROCAL.search(text)) and asymmetry_score(category, text) == 0


def asymmetry_score(category: str, text: str) -> int:
    triggered, _, _ = apply_rules(category, text)
    return sum(_WEIGHTS.get(r, 1) for r in triggered if r in ASYMMETRY_RULES)


_WORD = re.compile(r"[A-Za-z][A-Za-z'-]{3,}")
_STOP = set("this that with shall such which other party parties agreement thereof herein from have will been under "
            "each either their into upon than then were where when whether hereby hereunder".split())
MIN_OVERLAP = 0.3


def vocabulary_overlap(original: str, proposed: str) -> float:
    """Part des mots significatifs de l'original qu'on retrouve dans la suggestion."""
    a = {w.lower() for w in _WORD.findall(original)} - _STOP
    b = {w.lower() for w in _WORD.findall(proposed)} - _STOP
    return len(a & b) / max(1, len(a))


def replaced_numbers(original: str, proposed: str) -> list[str]:
    """Chiffres de l'original disparus alors que des espaces réservés ont été ajoutés."""
    added = set(PLACEHOLDER.findall(proposed)) - set(PLACEHOLDER.findall(original))
    if not added:
        return []
    return sorted(set(NUM.findall(original)) - set(NUM.findall(proposed)))


def bad_placeholders(original: str, proposed: str) -> list[str]:
    """Espaces réservés non prévus (ex. [SECTION_A]), sauf s'ils étaient déjà dans l'original (ex. [***])."""
    found = set(PLACEHOLDER.findall(proposed)) - set(PLACEHOLDER.findall(original))
    return sorted(p for p in found if p.strip() not in ALLOWED_PLACEHOLDERS)

SYSTEM = (
    "You check a proposed rewrite of a contract clause whose goal is to make it MORE BALANCED between the parties. "
    "Making a right or protection reciprocal, adding a notice period, a cap, a limited duration or scope, or "
    "replacing numbers with placeholders such as [NUMBER] or [AMOUNT] are the EXPECTED changes: they do NOT change "
    "the business purpose. Answer ok=false ONLY if the rewrite: (a) deals with a different subject; (b) drops an "
    "important condition, exception or time window of the original; (c) invents specific numbers, formulas, "
    "obligations or exceptions; (d) contradicts itself; (e) imposes on a party an obligation that makes no "
    "commercial sense for that party; or (f) is not more balanced than the original. Otherwise ok=true. "
    "problems: short list in French."
)


ROLE_SYSTEM = (
    "You check a rewrite of a contract clause for FAKE RECIPROCITY. Compare the original and the rewrite. "
    "List every obligation, restriction or grant that the rewrite imposes on a party that the original did NOT "
    "bind. For each one, decide whether that party could reasonably accept it given its role in the deal. "
    "Examples that are NOT reasonable: a licensor barred from using or competing with its own know-how; a buyer "
    "barred from competing with the business it just bought; a company granting its brand or likeness to the "
    "person it pays to endorse it; a marketplace barred from its own core business; a party licensed rights it "
    "already owns. Making a termination right, a notice period or a liability exclusion apply to both parties IS "
    "reasonable. ok=false if at least one added obligation is not reasonable. problem: one short sentence in French."
)


class _RoleCheck(BaseModel):
    ok: bool
    problem: str = ""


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
        cat = by_id[cid].category
        if s.no_change:   # le Rédacteur dit « déjà équilibrée » : on vérifie que c'est bien réciproque
            if not already_balanced(cat, s.original):
                problems.append("La clause n'est pas réciproque : une réécriture est nécessaire.")
            critiques[cid] = Critique(clause_id=cid, status="ok" if not problems else "a_corriger", problems=problems)
            continue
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
        if "[À RÉDIGER" in s.proposed:
            problems.append("Aucune réécriture proposée (modèle à rédiger par un juriste).")
        overlap = vocabulary_overlap(s.original, s.proposed)
        if overlap < MIN_OVERLAP:
            problems.append(f"La suggestion ne reprend que {overlap:.0%} du vocabulaire de l'original : "
                            "l'objet de la clause risque d'être perdu.")
        lost = replaced_numbers(s.original, s.proposed)
        if lost:
            problems.append(f"Chiffres de l'original remplacés par des espaces réservés : {lost} -> garder les "
                            "chiffres convenus.")
        bad = bad_placeholders(s.original, s.proposed)
        if bad:
            problems.append(f"Espaces réservés non autorisés : {bad} -> garder le texte de l'original.")
        old, new = asymmetry_score(cat, s.original), asymmetry_score(cat, s.proposed)
        if (old > 0 and new >= old) or new > old:
            problems.append(f"Le déséquilibre ne diminue pas (score d'asymétrie {old} -> {new}).")
        if not problems and llm_enabled():
            res = ask_structured(SYSTEM, f"Original:\n{s.original}\n\nRewrite:\n{s.proposed}", _Judge)
            if res and not res.ok:
                problems.extend(res.problems or ["Rejeté par le juge LLM."])
        if not problems and llm_enabled():
            role = ask_structured(ROLE_SYSTEM, f"Original:\n{s.original}\n\nRewrite:\n{s.proposed}", _RoleCheck)
            if role and not role.ok:
                problems.append("Fausse réciprocité : " + (role.problem or "obligation sans sens pour cette partie."))
        critiques[cid] = Critique(clause_id=cid, status="ok" if not problems else "a_corriger", problems=problems)

    n_bad = sum(c.status != "ok" for c in critiques.values())
    log = state.get("log", []) + [f"Vérificateur : {n_bad} suggestion(s) à corriger"]
    return {"critiques": critiques, "log": log}
