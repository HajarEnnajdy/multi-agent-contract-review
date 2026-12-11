"""Évaluation de l'Extracteur sur les contrats de test CUAD.

Lance l'Extracteur sur les N premiers contrats de test, ENREGISTRE les prédictions dans
outputs/predictions/, puis affiche trois métriques (voir eval/metrics.py) :
  - par passage   : chaque passage annoté doit être retrouvé (la plus sévère) ;
  - par contrat   : la catégorie est-elle détectée dans le contrat ? (utilité pour l'utilisateur) ;
  - localisation  : quand la catégorie est détectée, la citation couvre-t-elle >= 50 % du bon passage ?

Les prédictions enregistrées permettent de recalculer les métriques plus tard, SANS relancer le LLM :
    python eval/recompute_metrics.py outputs/predictions/<fichier>.json

Lancement : python eval/eval_extraction.py --n 20
            LLM_BACKEND=none python eval/eval_extraction.py --n 20   # baseline mots-clés
"""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from projet44 import config  # noqa: E402
from projet44.agents.extractor import extractor_node  # noqa: E402
from projet44.ingestion.segmenter import segment  # noqa: E402
from metrics import compute, report  # noqa: E402


def safe(name: str) -> str:  # même règle que scripts/02_prepare_cuad.py
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name)[:150]


def load_gold() -> dict:
    gold = defaultdict(list)
    for line in (config.PROCESSED_DIR / "gold_test.jsonl").read_text(encoding="utf-8").splitlines():
        g = json.loads(line)
        if g["category"] in config.RISK_CATEGORIES:
            gold[g["contract"]].append(g)
    return gold


def run_tag() -> str:
    model = config.OLLAMA_MODEL.replace(":", "_") if config.LLM_BACKEND == "ollama" else "sans_llm"
    return f"{model}_{config.PREFILTER}_{config.PROMPT_VERSION}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="nombre de contrats de test")
    args = ap.parse_args()

    gold = load_gold()
    full = json.loads((config.RAW_DIR / "cuad" / "data" / "test.json").read_text(encoding="utf-8"))["data"]

    predictions = {}
    t0 = time.time()
    for doc in full[:args.n]:
        cid, text = safe(doc["title"]), doc["paragraphs"][0]["context"]
        preds = extractor_node({"sections": segment(text), "log": []})["clauses"]
        predictions[cid] = [{"category": p.category, "start": p.start, "end": p.end, "text": p.text,
                             "confidence": p.confidence, "method": p.method} for p in preds]
        print(f"  {cid[:60]:60s} prédites={len(preds):3d} gold={len(gold.get(cid, [])):3d}", flush=True)
    duration = time.time() - t0

    # enregistrement des prédictions (pour recalculer les métriques sans relancer le LLM)
    from projet44.agents.extractor import STATS
    out_dir = config.OUTPUT_DIR / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{run_tag()}_n{args.n}.json"
    meta = {"llm_backend": config.LLM_BACKEND, "model": config.OLLAMA_MODEL, "prefilter": config.PREFILTER,
            "prompt": config.PROMPT_VERSION, "n_contracts": len(predictions), "seconds": round(duration),
            "stats": dict(STATS)}
    out.write_text(json.dumps({"meta": meta, "predictions": predictions}, ensure_ascii=False, indent=1),
                   encoding="utf-8")

    res = compute(predictions, gold, config.RISK_CATEGORIES)
    print("\n" + report(res, config.RISK_CATEGORIES,
                        f"Modèle : {config.OLLAMA_MODEL if config.LLM_BACKEND == 'ollama' else 'aucun (mots-clés)'}, pré-filtre : {config.PREFILTER}, "
                        f"prompt : {config.PROMPT_VERSION}, {len(predictions)} contrats"))
    if STATS["citations"]:
        print(f"Citations du LLM : {STATS['citations']}, retrouvées par recherche souple : {STATS['fuzzy']}, "
              f"rejetées (introuvables) : {STATS['rejetees']} ({STATS['rejetees'] / STATS['citations']:.0%}), "
              f"hors catégories demandées : {STATS['hors_categories']}")
    print(f"Durée : {duration / 60:.1f} min, soit {duration / max(1, len(predictions)):.0f} s par contrat")
    print(f"Prédictions enregistrées dans {out}")


if __name__ == "__main__":
    main()
