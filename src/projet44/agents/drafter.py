"""Agent 4 — Rédacteur-Suggestions : reformule les clauses à risque moyen/élevé.

Il ne retravaille que les clauses sans suggestion ou rejetées par le Vérificateur,
en tenant compte des problèmes signalés (c'est la boucle de rétroaction).
"""
from pydantic import BaseModel

from ..llm import ask_structured, llm_enabled
from .critic import already_balanced
from ..schemas import Suggestion
from ..state import ContractState

SYSTEM = (
    "You are a contract drafter. Rewrite the clause so that it is more balanced between the parties, with the "
    "SMALLEST change that removes the imbalance. Rules:\n"
    "1. Keep the business purpose, the parties' names, section references, defined terms, and every condition, "
    "exception, carve-out and time window of the original, unless that element is itself the imbalance.\n"
    "2. Make a right or protection reciprocal ONLY when it makes commercial sense for both parties (e.g. a "
    "termination right, a liability exclusion, a notice period). If a restriction exists because of one party's "
    "role (a licensee using know-how, a seller in an acquisition, a person licensing her image, an exclusive "
    "distributor), do NOT impose it on the other party: limit it instead (shorter duration, narrower scope or "
    "territory, compensation, exit right).\n"
    "3. NEVER invent numbers, amounts, durations, formulas, new obligations or new exceptions. KEEP every number, "
    "duration, amount and section reference of the original exactly as written (including redaction marks such "
    "as [**] or [***]). Use a placeholder ([AMOUNT], [NUMBER], [DURATION], [PERCENTAGE], [TERRITORY], [DATE]) only "
    "for a NEW element you add, such as a new notice period or a new cap.\n"
    "4. If the clause is ALREADY reciprocal and balanced, set already_balanced=true and copy it unchanged.\n"
    "Write the clause in English (same language as the contract). 'rationale' in French. "
    "'reference_ids' = ids of the references you used."
)

# Modèles utilisés en mode sans LLM (baseline).
TEMPLATES = {
    "Termination For Convenience": "Either party may terminate this Agreement for convenience upon [NUMBER] days' prior written notice to the other party.",
    "Uncapped Liability": "Except for a party's indemnification obligations, neither party's aggregate liability under this Agreement shall exceed [AMOUNT].",
    "Cap On Liability": "Each party's aggregate liability arising out of this Agreement shall not exceed the fees paid or payable during the [NUMBER] months preceding the claim; this limitation applies equally to both parties.",
    "Non-Compete": "During the term and for [DURATION] thereafter, within [TERRITORY], neither party shall market a product that directly competes with the Products, subject to the exceptions agreed by both parties.",
    "Exclusivity": "The exclusivity granted hereunder is limited to [TERRITORY] and [DURATION], and either party may end it upon [NUMBER] days' written notice if the minimum targets are not met.",
    "Ip Ownership Assignment": "Each party retains ownership of its pre-existing intellectual property; intellectual property jointly developed shall be owned as agreed in writing by both parties.",
    "Liquidated Damages": "Any liquidated damages shall be a reasonable pre-estimate of loss, shall not exceed [AMOUNT], and shall apply reciprocally to both parties.",
    "Renewal Term": "This Agreement shall renew for successive periods of [DURATION] unless either party gives written notice of non-renewal at least [NUMBER] days before the end of the then-current term.",
}


class _Draft(BaseModel):
    proposed: str
    rationale: str
    reference_ids: list[str] = []
    already_balanced: bool = False


def drafter_node(state: ContractState) -> dict:
    suggestions = dict(state.get("suggestions", {}))
    critiques = state.get("critiques", {})
    iteration = state.get("iterations", 0) + 1
    by_id = {c.id: c for c in state["clauses"]}

    for cid, risk in state["risks"].items():
        if risk.level == "faible":
            continue
        crit = critiques.get(cid)
        if cid in suggestions and (crit is None or crit.status == "ok"):
            continue  # déjà validée
        cl = by_id[cid]
        comp = state.get("comparisons", {}).get(cid)
        refs = comp.references if comp else []
        sugg = None
        if already_balanced(cl.category, cl.text):   # contrôle automatique : inutile d'appeler le LLM
            sugg = Suggestion(clause_id=cid, original=cl.text, proposed=cl.text, iteration=iteration, no_change=True,
                              rationale="Clause déjà réciproque, aucune asymétrie détectée (contrôle automatique).")
        elif llm_enabled():
            ref_txt = "\n\n".join(f"[{r.id}] {r.text[:700]}" for r in refs) or "none"
            feedback = ("\nPrevious attempt was rejected for: " + "; ".join(crit.problems)) if crit and crit.problems else ""
            user = (f"Category: {cl.category}\nRisk: {risk.level} ({', '.join(risk.imbalance_types)})\n"
                    f"Why: {risk.justification}\n\nClause:\n{cl.text}\n\nReference clauses:\n{ref_txt}{feedback}")
            res = ask_structured(SYSTEM, user, _Draft)
            if res and res.already_balanced:
                sugg = Suggestion(clause_id=cid, original=cl.text, proposed=cl.text, rationale=res.rationale,
                                  reference_ids=[], iteration=iteration, no_change=True)
            elif res:
                sugg = Suggestion(clause_id=cid, original=cl.text, proposed=res.proposed, rationale=res.rationale,
                                  reference_ids=res.reference_ids, iteration=iteration)
        if sugg is None:
            proposed = TEMPLATES.get(cl.category, "[À RÉDIGER PAR UN JURISTE] " + cl.text)
            sugg = Suggestion(clause_id=cid, original=cl.text, proposed=proposed,
                              rationale="Modèle de clause réciproque (mode sans LLM).",
                              reference_ids=[r.id for r in refs[:1]], iteration=iteration)
        suggestions[cid] = sugg

    log = state.get("log", []) + [f"Rédacteur (itération {iteration}) : {len(suggestions)} suggestions"]
    return {"suggestions": suggestions, "iterations": iteration, "log": log}
