"""Règles déterministes : (1) mots-clés pour pré-filtrer les sections par catégorie,
(2) règles de déséquilibre traçables utilisées par le Détecteur et le Vérificateur.

Les règles sont volontairement simples : elles servent de baseline, de garde-fou et
d'explication. Enrichis-les au fil de ton analyse d'erreurs.
"""
import re

# --- 1. Mots-clés de pré-filtrage (en anglais : CUAD est en anglais) -------------------------
KEYWORDS: dict[str, list[str]] = {
    "Termination For Convenience": [r"terminat\w* (?:this agreement )?(?:at any time|for convenience|without cause|for any reason)"],
    "Uncapped Liability": [r"unlimited liabilit", r"shall not (?:apply|limit)\b.{0,80}(?:indemnif|gross negligence|willful)"],
    "Cap On Liability": [r"(?:aggregate|total|maximum) liabilit", r"in no event shall .{0,80}liab", r"shall not exceed"],
    "Non-Compete": [r"non-?compet", r"shall not .{0,60}compet", r"competing (?:product|business)"],
    "Exclusivity": [r"\bexclusive\b", r"exclusively"],
    "Change Of Control": [r"change (?:of|in) control", r"merger", r"acquisition of .{0,40}(?:shares|stock|assets)"],
    "Anti-Assignment": [r"(?:may|shall) not (?:assign|transfer)", r"without the prior written consent .{0,60}assign", r"assignment"],
    "Ip Ownership Assignment": [r"hereby assigns?", r"(?:shall be|is) the (?:sole and )?exclusive property", r"work made for hire"],
    "Liquidated Damages": [r"liquidated damages", r"termination fee", r"as a penalty"],
    "Most Favored Nation": [r"most favou?red", r"no less favou?rable", r"better (?:price|terms)"],
    "Renewal Term": [r"automatically (?:be )?renew", r"successive .{0,30}(?:term|period)", r"renewal term"],
    "Governing Law": [r"governed by,? (?:and construed (?:in accordance with|under) )?the laws?", r"governing law", r"laws of the state of"],
    "Minimum Commitment": [r"minimum (?:purchase|order|quantity|commitment|annual)"],
    "Audit Rights": [r"\baudit", r"inspect .{0,40}(?:books|records)"],
    "Insurance": [r"insurance", r"insured"],
}
_COMPILED = {c: [re.compile(p, re.IGNORECASE | re.DOTALL) for p in pats] for c, pats in KEYWORDS.items()}


def candidate_categories(text: str) -> list[str]:
    """Catégories dont au moins un motif apparaît dans le texte."""
    return [c for c, pats in _COMPILED.items() if any(p.search(text) for p in pats)]


def best_sentence(text: str, category: str) -> tuple[int, int] | None:
    """Phrase (offsets relatifs) contenant le premier motif de la catégorie — utilisé en mode sans LLM."""
    for p in _COMPILED.get(category, []):
        m = p.search(text)
        if m:
            s = max(text.rfind(". ", 0, m.start()) + 2, text.rfind("\n\n", 0, m.start()) + 2, 0)
            e = text.find(". ", m.end())
            e = len(text) if e == -1 else e + 1
            return s, min(e, s + 800)
    return None


# --- 2. Règles de déséquilibre ------------------------------------------------------------------
IMBALANCE_RULES = [
    # (identifiant, catégories concernées, motif, type de déséquilibre, poids)
    # Les règles listées dans ONE_SIDED_ONLY ne comptent que si la clause n'est pas réciproque.
    ("resiliation_sans_motif", {"Termination For Convenience"},
     r"at any time|for any reason|without cause|for convenience", "resiliation_unilaterale", 2),
    ("resiliation_sans_preavis", {"Termination For Convenience"},
     r"immediately|without (?:prior )?notice", "resiliation_unilaterale", 1),
    ("responsabilite_illimitee", {"Uncapped Liability"}, r".", "limitation_responsabilite", 3),
    ("exclusion_totale", {"Cap On Liability"},
     r"in no event shall .{0,40}be liable|shall have no liability", "limitation_responsabilite", 1),
    ("non_concurrence_longue", {"Non-Compete"},
     r"(?:three|four|five|ten|[3-9]|\d{2})\s*\(?\d*\)?\s*years?|perpetual|indefinite", "restriction_concurrence", 2),
    ("non_concurrence_mondiale", {"Non-Compete", "Exclusivity"},
     r"worldwide|throughout the world|anywhere in the world", "restriction_concurrence", 1),
    ("cession_ip_totale", {"Ip Ownership Assignment"},
     r"all right, title and interest|hereby (?:irrevocably )?assigns", "propriete_intellectuelle", 2),
    ("modification_unilaterale", None,
     r"(?:may|reserves the right to) (?:amend|modify|change) (?:this agreement|these terms|the terms)", "modification_unilaterale", 2),
    ("penalite", {"Liquidated Damages"}, r".", "penalite", 1),
    ("renouvellement_auto_long_preavis", {"Renewal Term"},
     r"(?:ninety|one hundred|180|120|90)\s*\(?\d*\)?\s*days", "renouvellement_automatique", 1),
    ("arbitrage", None, r"binding arbitration|shall be settled by arbitration", "arbitrage", 1),
]
ONE_SIDED_ONLY = {"resiliation_sans_motif", "resiliation_sans_preavis"}

_RULES = [(rid, cats, re.compile(p, re.IGNORECASE | re.DOTALL), typ, w) for rid, cats, p, typ, w in IMBALANCE_RULES]

# Une clause qui n'accorde un droit qu'à une seule partie -> asymétrie
ONE_SIDED = re.compile(r"\b(?:only|solely)\b.{0,60}\b(?:may|shall have the right)\b|"
                       r"\b(?:licensor|company|supplier|provider|distributor|licensee|customer)\b may (?:terminate|amend|modify)",
                       re.IGNORECASE | re.DOTALL)
MUTUAL = re.compile(r"\beither party\b|\beach party\b|\bmutual(?:ly)?\b|\bboth parties\b", re.IGNORECASE)


def apply_rules(category: str, text: str) -> tuple[list[str], list[str], int]:
    """Renvoie (règles déclenchées, types de déséquilibre, score)."""
    triggered, types, score = [], [], 0
    mutual = bool(MUTUAL.search(text))
    for rid, cats, pat, typ, w in _RULES:
        if rid in ONE_SIDED_ONLY and mutual:
            continue
        if (cats is None or category in cats) and pat.search(text):
            triggered.append(rid); types.append(typ); score += w
    if ONE_SIDED.search(text) and not mutual:
        triggered.append("asymetrie_droits"); types.append("asymetrie"); score += 2
    return triggered, sorted(set(types)), score


def level_from_score(score: int) -> str:
    return "eleve" if score >= 3 else "moyen" if score >= 1 else "faible"
