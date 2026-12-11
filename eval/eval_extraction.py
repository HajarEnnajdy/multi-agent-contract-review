"""Évaluation de l'Extracteur sur les contrats de test CUAD.

Une clause prédite est correcte (vrai positif) si elle chevauche une annotation de la même
catégorie dans le même contrat. On calcule précision / rappel / F1 par catégorie et au global.

Lancement : python eval/eval_extraction.py --n 20
            LLM_BACKEND=none python eval/eval_extraction.py --n 20   # baseline mots-clés
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from projet44 import config  # noqa: E402
from projet44.agents.extractor import extractor_node  # noqa: E402
from projet44.ingestion.segmenter import segment  # noqa: E402



def safe(name: str) -> str:  # même règle que scripts/02_prepare_cuad.py
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name)[:150]


def overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0)) > 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="nombre de contrats de test")
    args = ap.parse_args()

    gold = defaultdict(list)
    for line in (config.PROCESSED_DIR / "gold_test.jsonl").read_text(encoding="utf-8").splitlines():
        g = json.loads(line)
        if g["category"] in config.RISK_CATEGORIES:
            gold[g["contract"]].append(g)

    full = json.loads((config.RAW_DIR / "cuad" / "data" / "test.json").read_text(encoding="utf-8"))["data"]

    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    for doc in full[:args.n]:
        cid, text = safe(doc["title"]), doc["paragraphs"][0]["context"]
        preds = extractor_node({"sections": segment(text), "log": []})["clauses"]
        golds = gold.get(cid, [])
        matched = set()
        for p in preds:
            hit = [i for i, g in enumerate(golds) if g["category"] == p.category
                   and overlap(p.start, p.end, g["start"], g["start"] + len(g["text"]))]
            if hit:
                tp[p.category] += 1; matched.update(hit)
            else:
                fp[p.category] += 1
        for i, g in enumerate(golds):
            if i not in matched:
                fn[g["category"]] += 1
        print(f"  {cid[:60]:60s} prédites={len(preds):3d} gold={len(golds):3d}")

    def prf(t, f_p, f_n):
        p = t / (t + f_p) if t + f_p else 0.0
        r = t / (t + f_n) if t + f_n else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    print(f"\nBackend : {config.LLM_BACKEND}\n{'Catégorie':35s}  P      R      F1    (TP/FP/FN)")
    for c in config.RISK_CATEGORIES:
        p, r, f = prf(tp[c], fp[c], fn[c])
        print(f"{c:35s} {p:.2f}  {r:.2f}  {f:.2f}   ({tp[c]}/{fp[c]}/{fn[c]})")
    P, R, F = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    print(f"{'MICRO (global)':35s} {P:.2f}  {R:.2f}  {F:.2f}")
    from projet44.agents.extractor import STATS
    if STATS["citations"]:
        print(f"Citations du LLM : {STATS['citations']}, retrouvées par recherche souple : {STATS['fuzzy']}, "
              f"rejetées (introuvables) : {STATS['rejetees']} ({STATS['rejetees'] / STATS['citations']:.0%}), "
              f"hors catégories demandées : {STATS['hors_categories']}")
    print(f"Pré-filtre : {config.PREFILTER}, prompt : {config.PROMPT_VERSION}")


if __name__ == "__main__":
    main()
