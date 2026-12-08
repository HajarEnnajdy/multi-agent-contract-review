"""Analyse d'un contrat de bout en bout, en ligne de commande.

Exemples :
  python scripts/analyze.py data/contrats/MON_CONTRAT.txt               # validation interactive
  python scripts/analyze.py contrat.pdf --auto-approve                  # tout accepter
  LLM_BACKEND=none python scripts/analyze.py contrat.txt --auto-approve  # sans LLM (baseline)
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from langgraph.types import Command  # noqa: E402

from projet44 import config  # noqa: E402
from projet44.graph import build_graph  # noqa: E402
from projet44.ingestion.pdf_parser import load_contract  # noqa: E402


def ask_human(payload: dict, auto: bool) -> dict:
    decisions = {}
    for s in payload["suggestions"]:
        if auto:
            decisions[s["clause_id"]] = "acceptee"
            continue
        print("\n" + "=" * 80)
        print(f"[{s['clause_id']}] (vérificateur : {s['critic']})")
        print("ORIGINAL :", s["original"][:600])
        print("PROPOSÉ  :", s["proposed"])
        print("POURQUOI :", s["rationale"])
        ans = input("Accepter ? [o/n] ").strip().lower()
        decisions[s["clause_id"]] = "acceptee" if ans.startswith("o") else "rejetee"
    return decisions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("contract")
    ap.add_argument("--auto-approve", action="store_true")
    args = ap.parse_args()

    path = Path(args.contract)
    app = build_graph()
    cfg = {"configurable": {"thread_id": path.stem}}
    state = {"contract_id": path.stem, "raw_text": load_contract(path)}

    result = app.invoke(state, cfg)
    while "__interrupt__" in result:                       # le graphe attend l'humain
        payload = result["__interrupt__"][0].value
        result = app.invoke(Command(resume=ask_human(payload, args.auto_approve)), cfg)

    for line in result.get("log", []):
        print("  -", line)
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    out = config.OUTPUT_DIR / f"{path.stem}_rapport.json"
    out.write_text(json.dumps(result["report"], ensure_ascii=False, indent=2), encoding="utf-8")
    r = result["report"]
    print(f"\nScore global : {r['global_risk_score']}/100 ({r['global_risk_level']}) — "
          f"{r['n_clauses']} clauses, {r['n_risky']} à risque, absentes : {r['missing_categories']}")
    print(f"Rapport écrit dans {out}")


if __name__ == "__main__":
    main()
