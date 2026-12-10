"""Agent 1 — Extracteur-Clauses.

Deux passes : (1) pré-filtrage par mots-clés (rapide, pas de LLM) pour savoir quelles
catégories chercher dans chaque section ; (2) le LLM confirme et cite le passage exact.
Toute citation introuvable mot pour mot dans le contrat est rejetée (anti-hallucination).
"""
import csv
import json
import re
from functools import lru_cache

from pydantic import BaseModel, Field

from .. import config
from ..llm import ask_structured, llm_enabled
from ..schemas import Clause, Section
from ..state import ContractState
from ..tools.rules import best_sentence, candidate_categories

HINTS = {
    "Termination For Convenience": "a party may terminate without cause / for convenience / at any time",
    "Uncapped Liability": "liability that is NOT limited (e.g. exclusions from the cap for indemnity, gross negligence)",
    "Cap On Liability": "a maximum amount or limit on damages a party can owe",
    "Non-Compete": "a party is prohibited from competing or working with competitors",
    "Exclusivity": "exclusive dealing, exclusive rights, or obligation to buy/sell only from one party",
    "Change Of Control": "rights or consequences triggered by a merger, acquisition or change of control",
    "Anti-Assignment": "assignment/transfer of the contract requires consent or is forbidden",
    "Ip Ownership Assignment": "intellectual property created is assigned to / owned by a party",
    "Liquidated Damages": "pre-set damages or termination fees",
    "Most Favored Nation": "a party must get terms at least as good as any third party",
    "Renewal Term": "automatic renewal or extension of the term",
    "Governing Law": "which law governs the contract",
    "Minimum Commitment": "minimum purchase / order / volume obligations",
    "Audit Rights": "right to audit or inspect books and records",
    "Insurance": "obligation to maintain insurance",
}

# --- Prompt v3 : descriptions officielles de CUAD + exemples réels (few-shot) ----------------
# Les exemples viennent du clausier, donc UNIQUEMENT des contrats d'entraînement (pas de fuite).

@lru_cache(maxsize=1)
def official_descriptions() -> dict[str, str]:
    """Descriptions des catégories rédigées par les juristes de CUAD (category_descriptions.csv)."""
    path = config.RAW_DIR / "cuad" / "category_descriptions.csv"
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in list(csv.reader(f))[1:]:
            name = row[0].replace("Category:", "").strip().lower()
            out[name] = " ".join(row[1].replace("Description:", "").split())
    return out


@lru_cache(maxsize=1)
def fewshot_examples(k: int = 2) -> dict[str, list[str]]:
    """k exemples courts par catégorie, tirés du clausier (contrats d'entraînement), de contrats différents."""
    path = config.PROCESSED_DIR / "clausier.jsonl"
    if not path.exists():
        return {}
    by_cat: dict[str, list[dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        r["text"] = " ".join(r["text"].split())
        if 80 <= len(r["text"]) <= 350:
            by_cat.setdefault(r["category"], []).append(r)
    out = {}
    for cat, rows in by_cat.items():
        rows.sort(key=lambda r: r["id"])            # ordre stable -> prompt reproductible
        chosen, sources = [], set()
        for r in rows:
            if r["source"] not in sources:
                chosen.append(r["text"]); sources.add(r["source"])
            if len(chosen) == k:
                break
        out[cat] = chosen
    return out


def describe_categories(cats: list[str]) -> str:
    """Texte qui présente les catégories au LLM, selon la version du prompt."""
    if config.PROMPT_VERSION == "v2":
        return "\n".join(f"- {c}: {HINTS.get(c, '')}" for c in cats)
    desc, ex = official_descriptions(), fewshot_examples()
    lines = []
    for c in cats:
        lines.append(f"- {c}: {desc.get(c.lower(), HINTS.get(c, ''))}")
        for e in ex.get(c, []):
            lines.append(f'    Example: "{e}"')
    return "\n".join(lines)


SYSTEM = (
    "You are a contract review assistant. You extract clauses from commercial contracts. "
    "Extract EVERY passage of the section that belongs to one of the listed categories: "
    "a category can appear several times in the same section, return one item per passage. "
    "Only extract a passage if the section really contains it. Each 'quote' MUST be copied "
    "verbatim from the section (exact characters, no paraphrase, no ellipsis), and should be "
    "one or two sentences long. If none of the categories is present, return an empty list."
)


class _Item(BaseModel):
    category: str
    quote: str
    confidence: float = Field(ge=0, le=1)


class _Extraction(BaseModel):
    items: list[_Item] = []


def _locate(quote: str, section: Section) -> tuple[int, int] | None:
    """Retrouve la citation dans la section (exacte, puis tolérante aux espaces)."""
    i = section.text.find(quote)
    if i >= 0:
        return section.start + i, section.start + i + len(quote)
    pattern = r"\s+".join(re.escape(w) for w in quote.split())
    m = re.search(pattern, section.text) if pattern else None
    return (section.start + m.start(), section.start + m.end()) if m else None


def _extract_section(section: Section, cats: list[str]) -> list[Clause]:
    found: list[Clause] = []
    if llm_enabled():
        cat_list = describe_categories(cats)
        user = f"Categories to look for (the examples come from OTHER contracts, never copy them):\n{cat_list}\n\nSection:\n\"\"\"\n{section.text}\n\"\"\""
        res = ask_structured(SYSTEM, user, _Extraction)
        for it in (res.items if res else []):
            if it.category not in cats:
                continue
            pos = _locate(it.quote, section)
            if pos is None:            # citation inventée -> rejetée
                continue
            found.append(Clause(id="", category=it.category, text=it.quote, section_id=section.id,
                                start=pos[0], end=pos[1], confidence=it.confidence, method="llm"))
    else:
        for c in cats:
            span = best_sentence(section.text, c)
            if span:
                s, e = span
                found.append(Clause(id="", category=c, text=section.text[s:e].strip(), section_id=section.id,
                                    start=section.start + s, end=section.start + e, confidence=0.5, method="keywords"))
    return found


def extractor_node(state: ContractState) -> dict:
    clauses: list[Clause] = []
    seen = set()
    for section in state["sections"]:
        cats = [c for c in candidate_categories(section.text) if c in config.RISK_CATEGORIES]
        if not cats:
            continue
        if config.VERBOSE:
            print(f"     section {section.id} ({len(section.text)} car.) : {', '.join(cats)}", flush=True)
        for cl in _extract_section(section, cats):
            key = (cl.category, cl.start // 200)
            if key in seen:
                continue
            seen.add(key)
            cl.id = f"C{len(clauses) + 1:02d}"
            clauses.append(cl)
    log = state.get("log", []) + [f"Extracteur : {len(clauses)} clauses trouvées"]
    return {"clauses": clauses, "log": log}
