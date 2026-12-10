"""Règles déterministes : (1) mots-clés pour pré-filtrer les sections par catégorie,
(2) règles de déséquilibre traçables utilisées par le Détecteur et le Vérificateur.

Les règles sont volontairement simples : elles servent de baseline, de garde-fou et
d'explication. Enrichis-les au fil de ton analyse d'erreurs.
"""
import re

# --- 1. Mots-clés de pré-filtrage (en anglais : CUAD est en anglais) -------------------------
KEYWORDS: dict[str, list[str]] = {
    # v2 : enrichis à partir des clauses ratées affichées par eval/diagnose_recall.py
    "Termination For Convenience": [r"terminat\w*.{0,80}(?:convenience|without cause|for any reason|at any time)",
                                    r"right to terminate", r"may terminate"],
    "Uncapped Liability": [r"unlimited liabilit", r"shall not (?:apply|limit)\b.{0,80}(?:indemnif|gross negligence|willful)",
                           r"(?:except|excluding|other than)\b.{0,150}(?:in no event|liab)",
                           r"not apply to.{0,80}(?:indemnif|confidential|gross negligence|willful)"],
    "Cap On Liability": [r"(?:aggregate|total|maximum|cumulative) liabilit", r"in no event (?:shall|will)",
                         r"shall not exceed", r"(?:will|shall) not be liable", r"liabilit\w*.{0,80}(?:limited to|not exceed)",
                         r"sole (?:and exclusive )?remed", r"consequential damages"],
    "Non-Compete": [r"non-?compet", r"shall not .{0,60}compet", r"competing", r"compet\w* (?:product|business|service)",
                    r"(?:shall|will) not (?:conduct|engage|enter into|participate)"],
    "Exclusivity": [r"\bexclusive\b", r"exclusively", r"\bsole (?:supplier|distributor|provider|source)",
                    r"not .{0,60}(?:sell|supply|distribute|purchase).{0,80}(?:any other|third part)"],
    "Change Of Control": [r"change (?:of|in) control", r"merger", r"acquisition of .{0,40}(?:shares|stock|assets)",
                          r"(?:sale|transfer) of (?:all|substantially all)", r"controlling interest",
                          r"ceases? .{0,40}(?:business|operations)", r"terminate this agreement .{0,40}notice .{0,20}if"],
    "Anti-Assignment": [r"(?:may|shall|will) not (?:be )?(?:assign|transfer|subcontract|delegate)",
                        r"without the prior written consent .{0,60}assign", r"assignment", r"subcontract", r"\btransferred\b"],
    "Ip Ownership Assignment": [r"hereby (?:\w+ )?assigns?", r"(?:shall|will|agrees to) assign",
                                r"(?:shall be|is|remain) the (?:sole and )?(?:exclusive )?property", r"work made for hire",
                                r"right,? title,? and interest", r"vest in", r"\bownership\b"],
    "Liquidated Damages": [r"liquidated damages", r"termination (?:fee|payment)", r"as a penalty", r"buy ?out",
                           r"\bpenalt"],
    "Most Favored Nation": [r"most favou?red", r"no less favou?rable", r"(?:better|lower) (?:price|terms|limit)",
                            r"more favou?rable"],
    "Renewal Term": [r"automatically (?:be )?renew", r"successive .{0,30}(?:term|period)", r"renewal", r"renew",
                     r"\bextension\b", r"\bextend"],
    "Governing Law": [r"governed", r"governing law", r"laws of the"],
    "Minimum Commitment": [r"\bminimum\b", r"\bat least\b", r"no (?:less|fewer) than"],
    "Audit Rights": [r"\baudit", r"\binspect", r"books and records", r"\brecords\b"],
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
