"""Diagnostic du rappel de l'Extracteur (sans LLM, rapide : tourne sur PC).

Pour chaque annotation des juristes (gold) dans les contrats de test, on cherche POURQUOI
l'Extracteur pourrait la rater, avant même d'appeler le LLM :

  1. "hors_section"  : l'annotation est à cheval sur deux sections (découpage) ;
  2. "prefiltre"     : sa section ne contient aucun mot-clé de la catégorie -> le LLM ne la voit jamais ;
  3. "doublon"       : elle est dans une section qui contient DÉJÀ une autre annotation de la même
                       catégorie -> l'Extracteur ne garde qu'une citation par catégorie et par section ;
  4. "atteignable"   : rien ne l'empêche d'être trouvée ; c'est alors au LLM de la trouver.

Le taux d'annotations "atteignables" est le RAPPEL MAXIMAL possible avec l'architecture actuelle,
quel que soit le LLM. Si ce plafond est bas, changer de modèle ne servira à rien.

Lancement : python eval/diagnose_recall.py --n 102
"""
import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from projet44 import config  # noqa: E402
from projet44.ingestion.segmenter import segment  # noqa: E402
from projet44.tools.prefilter import candidates  # noqa: E402


def safe(name: str) -> str:  # même règle que scripts/02_prepare_cuad.py
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name)[:150]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=102, help="nombre de contrats de test")
    ap.add_argument("--exemples", type=int, default=2, help="exemples ratés par le pré-filtre, par catégorie")
    args = ap.parse_args()

    gold = defaultdict(list)
    for line in (config.PROCESSED_DIR / "gold_test.jsonl").read_text(encoding="utf-8").splitlines():
        g = json.loads(line)
        if g["category"] in config.RISK_CATEGORIES:
            gold[g["contract"]].append(g)

    docs = json.loads((config.RAW_DIR / "cuad" / "data" / "test.json").read_text(encoding="utf-8"))["data"]
    stats = defaultdict(Counter)          # catégorie -> raison -> nombre
    examples = defaultdict(list)          # catégorie -> extraits ratés par le pré-filtre
    n_calls, n_pairs, n_docs = 0, 0, 0   # coût : appels LLM (sections candidates) et paires (section, catégorie)

    for doc in docs[:args.n]:
        cid, text = safe(doc["title"]), doc["paragraphs"][0]["context"]
        sections = segment(text)
        cands = {s.id: set(candidates(s.text)) for s in sections}
        n_docs += 1
        n_calls += sum(1 for c in cands.values() if c)
        n_pairs += sum(len(c) for c in cands.values())
        seen = set()                       # (section, catégorie) déjà couvertes
        for g in sorted(gold.get(cid, []), key=lambda x: x["start"]):
            s0, s1 = g["start"], g["start"] + len(g["text"])
            sec = next((s for s in sections if s.start <= s0 < s.end), None)
            if sec is None or s1 > sec.end + 5:
                reason = "hors_section"
            elif g["category"] not in cands[sec.id]:
                reason = "prefiltre"
                if len(examples[g["category"]]) < args.exemples:
                    examples[g["category"]].append(g["text"][:220].replace("\n", " "))
            elif (sec.id, g["category"]) in seen:
                reason = "doublon"
            else:
                reason = "atteignable"
                seen.add((sec.id, g["category"]))
            stats[g["category"]][reason] += 1

    reasons = ["atteignable", "prefiltre", "doublon", "hors_section"]
    print(f"Diagnostic sur {min(args.n, len(docs))} contrats de test — pré-filtre : {config.PREFILTER}\n")
    print(f"{'Catégorie':32s} {'total':>5s} " + " ".join(f"{r:>12s}" for r in reasons) + "   plafond")
    tot = Counter()
    for c in config.RISK_CATEGORIES:
        n = sum(stats[c].values())
        tot.update(stats[c])
        if n == 0:
            continue
        print(f"{c:32s} {n:5d} " + " ".join(f"{stats[c][r]:12d}" for r in reasons)
              + f"   {stats[c]['atteignable'] / n:6.0%}")
    n = sum(tot.values())
    print(f"{'TOTAL':32s} {n:5d} " + " ".join(f"{tot[r]:12d}" for r in reasons)
          + f"   {tot['atteignable'] / n:6.0%}")
    print(f"\nPlafond si le LLM trouve aussi les doublons (prompt v2 : toutes les citations) : "
          f"{(tot['atteignable'] + tot['doublon']) / n:.0%}")
    print(f"Coût : {n_calls / n_docs:.1f} appels LLM par contrat en moyenne "
          f"({n_pairs / n_docs:.1f} paires section-catégorie)")
    print("\nPart de chaque cause dans les annotations NON atteignables :")
    lost = n - tot["atteignable"]
    for r in reasons[1:]:
        print(f"  {r:13s} {tot[r]:5d}  ({tot[r] / lost:.0%})" if lost else "")

    print("\nExemples ratés par le pré-filtre (pour trouver les mots-clés qui manquent) :")
    for c in sorted(examples, key=lambda c: -stats[c]["prefiltre"]):
        print(f"\n[{c}] ({stats[c]['prefiltre']} ratées)")
        for e in examples[c]:
            print(f"   - {e}...")


if __name__ == "__main__":
    main()
