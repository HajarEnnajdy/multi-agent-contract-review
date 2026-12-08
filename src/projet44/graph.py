"""Construction du graphe LangGraph : orchestration des agents, boucle de rétroaction,
validation humaine et mémoire (checkpointer)."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from . import config
from .agents.comparator import comparator_node
from .agents.critic import critic_node
from .agents.detector import detector_node
from .agents.drafter import drafter_node
from .agents.extractor import extractor_node
from .agents.reporter import reporter_node
from .ingestion.segmenter import segment
from .state import ContractState


def ingest_node(state: ContractState) -> dict:
    sections = segment(state["raw_text"])
    return {"sections": sections, "iterations": 0, "suggestions": {}, "critiques": {},
            "log": [f"Ingestion : {len(state['raw_text'])} caractères, {len(sections)} sections"]}


def human_review_node(state: ContractState) -> dict:
    """Pause du graphe : l'humain accepte/rejette chaque suggestion.

    Le programme appelant reprend avec Command(resume={"C01": "acceptee", ...}).
    """
    payload = [{"clause_id": cid, "original": s.original, "proposed": s.proposed, "rationale": s.rationale,
                "critic": state["critiques"].get(cid).status if cid in state["critiques"] else None}
               for cid, s in state.get("suggestions", {}).items()]
    decisions = interrupt({"suggestions": payload})
    log = state.get("log", []) + [f"Validation humaine : {len(decisions or {})} décisions"]
    return {"human_decisions": decisions or {}, "log": log}


def route_after_detect(state: ContractState) -> str:
    return "draft" if any(r.level != "faible" for r in state["risks"].values()) else "report"


def route_after_critique(state: ContractState) -> str:
    all_ok = all(c.status == "ok" for c in state.get("critiques", {}).values())
    if all_ok or state.get("iterations", 0) >= config.MAX_CRITIQUE_ITERATIONS:
        return "human_review"
    return "draft"   # boucle de rétroaction


# Classes Pydantic stockées dans l'état : on autorise explicitement leur (dé)sérialisation
# par le checkpointer (mesure de sécurité de LangGraph).
_SCHEMAS = ["Section", "Clause", "Reference", "Comparison", "RiskAssessment", "Suggestion", "Critique"]
SERDE = JsonPlusSerializer(allowed_msgpack_modules=[("projet44.schemas", n) for n in _SCHEMAS])


def _show(name, fn):
    """Enveloppe un nœud pour afficher en direct quel agent travaille et combien de temps il prend."""
    import time

    def wrapped(state):
        t0 = time.time()
        if config.VERBOSE:
            print(f"  >> {name} ...", flush=True)
        out = fn(state)
        if config.VERBOSE:
            print(f"  << {name} terminé en {time.time() - t0:.1f} s", flush=True)
        return out
    return wrapped


def build_graph(with_human: bool = True, checkpointer=None):
    g = StateGraph(ContractState)
    g.add_node("ingest", _show("ingest", ingest_node))
    g.add_node("extract", _show("extract", extractor_node))
    g.add_node("compare", _show("compare", comparator_node))
    g.add_node("detect", _show("detect", detector_node))
    g.add_node("draft", _show("draft", drafter_node))
    g.add_node("critique", _show("critique", critic_node))
    g.add_node("report", _show("report", reporter_node))

    g.add_edge(START, "ingest")
    g.add_edge("ingest", "extract")
    g.add_edge("extract", "compare")
    g.add_edge("compare", "detect")
    g.add_conditional_edges("detect", route_after_detect, {"draft": "draft", "report": "report"})
    g.add_edge("draft", "critique")
    if with_human:
        g.add_node("human_review", human_review_node)
        g.add_conditional_edges("critique", route_after_critique, {"draft": "draft", "human_review": "human_review"})
        g.add_edge("human_review", "report")
    else:
        g.add_conditional_edges("critique", route_after_critique, {"draft": "draft", "human_review": "report"})
    g.add_edge("report", END)
    return g.compile(checkpointer=checkpointer or MemorySaver(serde=SERDE))
