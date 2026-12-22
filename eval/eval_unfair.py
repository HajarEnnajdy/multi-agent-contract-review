"""Évaluation du Détecteur-Déséquilibres sur UNFAIR-ToS (LexGLUE).

Question mesurée : le système reconnaît-il les clauses abusives, et leur type ?
Chaque phrase de test porte 0, 1 ou plusieurs des 8 types de clauses abusives.

Métriques :
  - par type      : précision, rappel, F1 pour chacun des 8 types ;
  - micro-F1      : tous les types ensemble (dominé par les types fréquents) ;
  - macro-F1      : moyenne des 8 F1 (chaque type compte autant) -> métrique officielle de LexGLUE avec micro-F1 ;
  - abusive ?     : détection binaire « phrase abusive (au moins un type) ou équitable ».

Échantillons :
  --echantillon tout       : tout le jeu de test (environ 1 600 phrases, dont environ 10 % abusives) ;
  --echantillon equilibre  : toutes les phrases abusives + autant de phrases équitables tirées au hasard
                             (plus rapide avec le LLM, et plus lisible ; à signaler dans le rapport).

Lancement :
  python eval/eval_unfair.py --mode rules                              # règles seules, sur PC
  python eval/eval_unfair.py --mode llm --echantillon equilibre --n 300   # avec le LLM (Colab)
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from projet44 import config  # noqa: E402
from projet44.tools.unfair_classifier import UNFAIR_TYPES, classify  # noqa: E402

DATASET, CONFIG = "coastalcph/lex_glue", "unfair_tos"


def load_unfair_test() -> list[dict]:
    """[{"text": ..., "labels": [noms de types]}, ...]. Essaie `datasets`, puis les fichiers parquet du Hub."""
    try:
        from datasets import load_dataset
        ds = load_dataset(DATASET, CONFIG, split="test")
        names = ds.features["labels"].feature.names
        return [{"text": r["text"], "labels": [names[i] for i in r["labels"]]} for r in ds]
    except Exception as exc:  # versions récentes de `datasets` : plus de scripts de chargement
        print(f"(chargement direct impossible : {type(exc).__name__} ; essai via les fichiers parquet du Hub)")
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download
    for rev in ("main", "refs/convert/parquet"):
        try:
            files = HfApi().list_repo_files(DATASET, repo_type="dataset", revision=rev)
        except Exception:
            continue
        cand = [f for f in files if CONFIG in f and "test" in f and f.endswith(".parquet")]
        if cand:
            df = pd.concat(pd.read_parquet(hf_hub_download(DATASET, f, repo_type="dataset", revision=rev))
                           for f in cand)
            return [{"text": t, "labels": [UNFAIR_TYPES[i] for i in ls]} for t, ls in zip(df["text"], df["labels"])]
    sys.exit("Impossible de télécharger UNFAIR-ToS. Vérifie ta connexion à huggingface.co.")


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rules", "llm", "clf", "hybride"], default="rules")
    ap.add_argument("--echantillon", choices=["tout", "equilibre"], default="tout")
    ap.add_argument("--n", type=int, default=0, help="nombre max de phrases (0 = toutes)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = load_unfair_test()
    n_unfair = sum(1 for d in data if d["labels"])
    print(f"UNFAIR-ToS test : {len(data)} phrases, dont {n_unfair} abusives ({n_unfair / len(data):.0%})")

    rng = random.Random(args.seed)
    if args.echantillon == "equilibre":
        unfair = [d for d in data if d["labels"]]
        fair_all = [d for d in data if not d["labels"]]
        fair = rng.sample(fair_all, min(len(unfair), len(fair_all)))
        data = unfair + fair
    rng.shuffle(data)
    if args.n:
        data = data[:args.n]
    print(f"Échantillon évalué : {len(data)} phrases ({args.echantillon}), mode : {args.mode}"
          + (f" ({config.OLLAMA_MODEL})" if args.mode == "llm" else ""))

    t0 = time.time()
    preds = []
    for i, d in enumerate(data, 1):
        preds.append(classify(d["text"], mode=args.mode))
        if args.mode in ("llm", "hybride") and i % 25 == 0:
            print(f"  {i}/{len(data)} phrases ({time.time() - t0:.0f} s)", flush=True)
    duration = time.time() - t0

    # métriques par type
    stats = {t: [0, 0, 0] for t in UNFAIR_TYPES}
    bin_ = [0, 0, 0]
    for d, p in zip(data, preds):
        g, p = set(d["labels"]), set(p)
        for t in UNFAIR_TYPES:
            stats[t][0] += t in g and t in p
            stats[t][1] += t in p and t not in g
            stats[t][2] += t in g and t not in p
        bin_[0] += bool(g) and bool(p); bin_[1] += bool(p) and not g; bin_[2] += bool(g) and not p

    print(f"\n{'Type de clause abusive':26s}   P     R     F1   (TP/FP/FN)  nb dans l'échantillon")
    f1s = []
    for t in UNFAIR_TYPES:
        p, r, f = prf(*stats[t]); f1s.append(f)
        print(f"{t:26s} {p:5.2f} {r:5.2f} {f:5.2f}   ({stats[t][0]}/{stats[t][1]}/{stats[t][2]})"
              f"   {stats[t][0] + stats[t][2]}")
    P, R, F = prf(*(sum(s[i] for s in stats.values()) for i in range(3)))
    print("-" * 80)
    print(f"{'MICRO':26s} {P:5.2f} {R:5.2f} {F:5.2f}")
    print(f"{'MACRO (moyenne des 8 F1)':26s} {'':11s} {sum(f1s) / len(f1s):5.2f}")
    bp, br, bf = prf(*bin_)
    print(f"{'Abusive ? (oui / non)':26s} {bp:5.2f} {br:5.2f} {bf:5.2f}   ({bin_[0]}/{bin_[1]}/{bin_[2]})")
    print(f"Durée : {duration / 60:.1f} min ({duration / max(1, len(data)):.1f} s par phrase)")

    out_dir = config.OUTPUT_DIR / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = {"llm": config.OLLAMA_MODEL.replace(":", "_"), "rules": "regles", "clf": "classifieur",
           "hybride": "hybride_" + config.OLLAMA_MODEL.replace(":", "_")}[args.mode]
    out = out_dir / f"unfair_{tag}_{args.echantillon}_n{len(data)}.json"
    out.write_text(json.dumps({"mode": args.mode, "model": config.OLLAMA_MODEL if args.mode == "llm" else None,
                               "echantillon": args.echantillon, "seed": args.seed,
                               "items": [{"text": d["text"], "gold": d["labels"], "pred": p}
                                         for d, p in zip(data, preds)]}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(f"Prédictions enregistrées dans {out}")


if __name__ == "__main__":
    main()
