"""Assemblage du rapport final (JSON validé par Pydantic)."""
from .. import config
from ..schemas import ClauseReport, ReviewReport
from ..state import ContractState

WEIGHT = {"faible": 0, "moyen": 1.5, "eleve": 3}


def build_report(state: ContractState) -> ReviewReport:
    risks, comps = state.get("risks", {}), state.get("comparisons", {})
    suggs, crits = state.get("suggestions", {}), state.get("critiques", {})
    decisions = state.get("human_decisions", {}) or {}
    items = []
    for cl in state["clauses"]:
        items.append(ClauseReport(
            clause=cl, comparison=comps.get(cl.id), risk=risks.get(cl.id), suggestion=suggs.get(cl.id),
            critic_status=crits[cl.id].status if cl.id in crits else None,
            user_decision=decisions.get(cl.id, "en_attente") if cl.id in suggs else None))
    n_risky = sum(r.level != "faible" for r in risks.values())
    # 70 points max pour les clauses à risque, 30 points max pour les clauses attendues absentes
    risk_part = 70 * sum(WEIGHT[r.level] for r in risks.values()) / (3 * max(5, len(items)))
    missing_part = 10 * len(state.get("missing_categories", []))
    score = int(min(100, round(min(70, risk_part) + min(30, missing_part))))
    level = "eleve" if score >= 60 else "moyen" if score >= 30 else "faible"
    return ReviewReport(contract_id=state["contract_id"], global_risk_score=score, global_risk_level=level,
                        n_clauses=len(items), n_risky=n_risky,
                        missing_categories=state.get("missing_categories", []),
                        clauses=items, llm_backend=config.LLM_BACKEND)


def reporter_node(state: ContractState) -> dict:
    report = build_report(state)
    log = state.get("log", []) + [f"Rapport : score {report.global_risk_score}/100 ({report.global_risk_level})"]
    return {"report": report.model_dump(), "log": log}
