"""Agent 2 — Comparateur-Standards : compare chaque clause aux clauses de référence (RAG)
et signale les catégories attendues absentes du contrat."""
from pydantic import BaseModel, Field

from .. import config
from ..llm import ask_structured, llm_enabled
from ..schemas import Comparison
from ..state import ContractState
from ..tools import vector_store

SYSTEM = (
    "You compare a contract clause with standard reference clauses of the same category. "
    "List concrete differences (scope, amounts, duration, notice, reciprocity, exceptions). "
    "deviation: 0 = equivalent to the references, 1 = very different and less balanced. "
    "Base your answer ONLY on the texts provided."
)


class _Cmp(BaseModel):
    deviation: float = Field(ge=0, le=1)
    differences: list[str] = []


def comparator_node(state: ContractState) -> dict:
    comparisons: dict[str, Comparison] = {}
    for cl in state["clauses"]:
        refs = vector_store.search(cl.text, cl.category, exclude_source=state["contract_id"])
        deviation, differences = (1 - max(r.score for r in refs)) if refs else 0.5, []
        method = "rag" if refs else "none"
        if llm_enabled() and refs:
            ref_txt = "\n\n".join(f"[{r.id}] {r.text[:800]}" for r in refs)
            res = ask_structured(SYSTEM, f"Category: {cl.category}\n\nClause:\n{cl.text}\n\nReferences:\n{ref_txt}", _Cmp)
            if res:
                deviation, differences, method = res.deviation, res.differences, "llm"
        comparisons[cl.id] = Comparison(clause_id=cl.id, deviation=round(deviation, 3),
                                        differences=differences, references=refs, method=method)

    found = {c.category for c in state["clauses"]}
    missing = [c for c in config.EXPECTED_CATEGORIES if c not in found]
    log = state.get("log", []) + [f"Comparateur : {len(comparisons)} comparaisons, absentes = {missing}"]
    return {"comparisons": comparisons, "missing_categories": missing, "log": log}
