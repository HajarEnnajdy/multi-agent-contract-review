"""État partagé du graphe LangGraph : la « mémoire de travail » commune à tous les agents."""
from typing import Optional, TypedDict

from .schemas import Clause, Comparison, Critique, RiskAssessment, Section, Suggestion


class ContractState(TypedDict, total=False):
    contract_id: str
    raw_text: str
    sections: list[Section]
    clauses: list[Clause]
    comparisons: dict[str, Comparison]        # clause_id -> comparaison
    missing_categories: list[str]
    risks: dict[str, RiskAssessment]          # clause_id -> risque
    suggestions: dict[str, Suggestion]        # clause_id -> suggestion
    critiques: dict[str, Critique]            # clause_id -> verdict du vérificateur
    iterations: int
    human_decisions: dict[str, str]           # clause_id -> "acceptee" / "rejetee"
    report: Optional[dict]
    log: list[str]                            # journal lisible des étapes
