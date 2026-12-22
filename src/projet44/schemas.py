"""Format de toutes les données échangées entre agents, et format du rapport final.

Règle d'or : chaque agent renvoie des objets de ce fichier, jamais du texte libre.
"""
from typing import Literal, Optional
from pydantic import BaseModel, Field

RiskLevel = Literal["faible", "moyen", "eleve"]


class Section(BaseModel):
    id: str
    title: str
    text: str
    start: int          # position du premier caractère dans le contrat
    end: int


class Clause(BaseModel):
    id: str
    category: str                         # une catégorie CUAD
    text: str                             # passage EXACT du contrat
    section_id: str
    start: int
    end: int
    confidence: float = Field(ge=0, le=1)
    method: str = "llm"                   # "llm" ou "keywords" (traçabilité)


class Reference(BaseModel):
    id: str
    category: str
    text: str
    source: str
    score: float


class Comparison(BaseModel):
    clause_id: str
    deviation: float = Field(ge=0, le=1, description="0 = identique aux standards, 1 = très éloignée")
    differences: list[str] = []
    references: list[Reference] = []
    method: str = "rag"  # "rag" (1 - score de similarité), "llm" (écart estimé par le LLM), "none" (aucune référence)


class RiskAssessment(BaseModel):
    clause_id: str
    level: RiskLevel
    imbalance_types: list[str] = []
    favored_party: Optional[str] = None
    justification: str
    rules_triggered: list[str] = []


class Suggestion(BaseModel):
    clause_id: str
    original: str
    proposed: str
    rationale: str
    reference_ids: list[str] = []
    iteration: int = 1
    no_change: bool = False   # le Rédacteur juge la clause déjà équilibrée et la laisse telle quelle


class Critique(BaseModel):
    clause_id: str
    status: Literal["ok", "a_corriger"]
    problems: list[str] = []


class ClauseReport(BaseModel):
    clause: Clause
    comparison: Optional[Comparison] = None
    risk: Optional[RiskAssessment] = None
    suggestion: Optional[Suggestion] = None
    critic_status: Optional[str] = None
    user_decision: Optional[Literal["acceptee", "rejetee", "en_attente"]] = None


class ReviewReport(BaseModel):
    contract_id: str
    global_risk_score: int = Field(ge=0, le=100)
    global_risk_level: RiskLevel
    n_clauses: int
    n_risky: int
    missing_categories: list[str]
    clauses: list[ClauseReport]
    llm_backend: str
