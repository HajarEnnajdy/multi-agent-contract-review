"""Recalcule les métriques à partir de prédictions enregistrées, SANS relancer le LLM.

Exemples :
    python eval/recompute_metrics.py outputs/predictions/qwen2.5_14b_hybrid_v2_n30.json
    python eval/recompute_metrics.py outputs/predictions/qwen2.5_14b_hybrid_v2_n30.json --categories binome

--categories binome  : les 5 catégories choisies par ta binôme (comparaison directe avec ses résultats)
--categories "A,B,C" : une liste au choix, séparée par des virgules
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from projet44 import config  # noqa: E402
from metrics import compute, report  # noqa: E402
from eval_extraction import load_gold  # noqa: E402

SUBSETS = {
    "binome": ["Termination For Convenience", "Cap On Liability", "Non-Compete", "Renewal Term", "Governing Law"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fichier", help="fichier de prédictions (outputs/predictions/...json)")
    ap.add_argument("--categories", default=None, help="'binome' ou une liste séparée par des virgules")
    args = ap.parse_args()

    data = json.loads(Path(args.fichier).read_text(encoding="utf-8"))
    cats = config.RISK_CATEGORIES
    if args.categories:
        cats = SUBSETS.get(args.categories) or [c.strip() for c in args.categories.split(",")]
        unknown = [c for c in cats if c not in config.RISK_CATEGORIES]
        if unknown:
            sys.exit(f"Catégories inconnues : {unknown}")

    m = data.get("meta", {})
    title = (f"{Path(args.fichier).name} — modèle {m.get('model')}, pré-filtre {m.get('prefilter')}, "
             f"prompt {m.get('prompt')}, {m.get('n_contracts')} contrats, {len(cats)} catégories")
    print(report(compute(data["predictions"], load_gold(), cats), cats, title))


if __name__ == "__main__":
    main()
