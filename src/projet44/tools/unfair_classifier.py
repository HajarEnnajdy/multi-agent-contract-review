"""Classifieur de clauses abusives (taxonomie UNFAIR-ToS de LexGLUE), utilisé par le Détecteur-Déséquilibres.

UNFAIR-ToS (Lippi et al., 2019 ; repris dans LexGLUE) annote des phrases de conditions d'utilisation
de services en ligne selon 8 types de clauses potentiellement abusives. Une phrase peut en avoir
plusieurs, ou aucun (phrase équitable).

Deux modes, comme le reste du système :
  - "rules" : motifs (expressions régulières) traçables, sans LLM -> baseline ;
  - "llm"   : le LLM classe la phrase, avec une définition de chaque type.
"""
import re

from pydantic import BaseModel

from ..llm import ask_structured, llm_enabled

# Ordre officiel des étiquettes dans LexGLUE (indices 0 à 7)
UNFAIR_TYPES = [
    "Limitation of liability", "Unilateral termination", "Unilateral change", "Content removal",
    "Contract by using", "Choice of law", "Jurisdiction", "Arbitration",
]

DEFINITIONS = {
    "Limitation of liability": "the provider excludes or limits its liability for damages, losses or harm",
    "Unilateral termination": "the provider may suspend or terminate the service or the user's account at its "
                              "discretion, without a reason or notice",
    "Unilateral change": "the provider may change the terms, the service or the prices unilaterally",
    "Content removal": "the provider may remove or delete the user's content at its discretion",
    "Contract by using": "the user is bound by the terms simply by using or accessing the service",
    "Choice of law": "a specific law governs the contract (not necessarily the user's own law)",
    "Jurisdiction": "disputes must be brought before specific courts or in a specific place",
    "Arbitration": "disputes are resolved by arbitration instead of courts",
}

# --- Mode "rules" ------------------------------------------------------------------------------
RULES = {
    "Limitation of liability": [r"\bliab(?:le|ility)", r"not (?:be )?responsible", r"\bas is\b",
                                r"(?:any|all) (?:direct|indirect|consequential|incidental|special) damages",
                                r"at (?:your|its) own risk", r"no warrant"],
    "Unilateral termination": [r"(?:terminate|suspend|cancel|disable|deactivate|close)\w*.{0,60}"
                               r"(?:account|access|service|membership|subscription|use)",
                               r"(?:at any time|without (?:prior )?notice|for any reason).{0,80}(?:terminat|suspend)"],
    "Unilateral change": [r"(?:change|modify|amend|update|revise|alter)\w*.{0,60}(?:terms|agreement|polic|"
                          r"these|service|prices?|fees?)", r"right to (?:change|modify|amend|update)"],
    "Content removal": [r"(?:remove|delete|disable|block|edit|refuse)\w*.{0,60}(?:content|material|post|"
                        r"submission|upload)"],
    "Contract by using": [r"by (?:using|accessing|registering|visiting|continuing|downloading|installing)",
                          r"(?:use|access) of (?:the|our|this) (?:service|site|website|app).{0,80}"
                          r"(?:agree|accept|constitut|bound)", r"continued use"],
    "Choice of law": [r"(?:governed|construed|interpreted)\s+(?:by|in accordance with|under).{0,40}laws?",
                      r"laws? of (?:the )?(?:state|province|country|commonwealth)", r"governing law"],
    "Jurisdiction": [r"jurisdiction", r"\bvenue\b", r"courts? (?:of|in|located|sitting)"],
    "Arbitration": [r"arbitrat"],
}
_RULES = {t: [re.compile(p, re.IGNORECASE | re.DOTALL) for p in ps] for t, ps in RULES.items()}


def classify_rules(text: str) -> list[str]:
    return [t for t in UNFAIR_TYPES if any(p.search(text) for p in _RULES[t])]


# --- Mode "llm" --------------------------------------------------------------------------------
SYSTEM = (
    "You classify sentences from online Terms of Service. For the sentence, return the list of unfair clause "
    "types it contains, chosen ONLY from the list below. A sentence can contain several types. "
    "Return an empty list if the sentence is fair or does not match any type.\n\n"
    + "\n".join(f"- {t}: {d}" for t, d in DEFINITIONS.items())
)


class _Unfair(BaseModel):
    labels: list[str] = []


def classify_llm(text: str) -> list[str] | None:
    """None si le LLM n'a pas répondu (on pourra alors se rabattre sur les règles)."""
    res = ask_structured(SYSTEM, f'Sentence:\n"""{text}"""', _Unfair)
    if res is None:
        return None
    norm = {t.lower(): t for t in UNFAIR_TYPES}
    return sorted({norm[l.strip().lower()] for l in res.labels if l.strip().lower() in norm},
                  key=UNFAIR_TYPES.index)


def classify(text: str, mode: str = "auto") -> list[str]:
    """mode : "rules", "llm", "clf" (classifieur appris), "hybride" (types du LLM confirmés par le
    classifieur appris) ou "auto" (LLM si disponible, sinon règles)."""
    from . import unfair_ml
    if mode == "clf":
        return unfair_ml.classify(text) if unfair_ml.available() else classify_rules(text)
    if mode == "hybride":
        if not unfair_ml.available():
            mode = "auto"
        elif not llm_enabled():
            return unfair_ml.classify(text)
        else:
            out = classify_llm(text)
            clf = unfair_ml.classify(text)
            return clf if out is None else [t for t in out if t in clf]
    if mode == "rules" or (mode == "auto" and not llm_enabled()):
        return classify_rules(text)
    out = classify_llm(text)
    return classify_rules(text) if out is None else out
