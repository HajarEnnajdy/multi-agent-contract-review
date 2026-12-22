"""Améliorer la précision du Détecteur : classifieur appris sur UNFAIR-ToS, seul et combiné au LLM.

Constat de départ (eval_unfair.py, jeu de test complet) : le LLM 14b retrouve 95 % des phrases abusives,
mais sa précision n'est que de 0,36 : il signale beaucoup de phrases équitables qui parlent d'arbitrage,
de résiliation, etc. Il reconnaît le SUJET, pas le caractère abusif.

Idée : apprendre ce qui distingue une clause abusive d'une clause équitable à partir des 5 532 phrases
annotées d'UNFAIR-ToS (partie TRAIN), puis s'en servir pour filtrer les alertes du LLM.

Étapes :
  1. entraînement : TF-IDF (mots + morceaux de mots) + régression logistique, un classifieur par type ;
  2. seuils : choisis sur la partie VALIDATION (2 275 phrases) pour maximiser le F1 de chaque type.
     Le jeu de TEST n'est jamais utilisé pour régler quoi que ce soit ;
  3. évaluation sur le TEST complet (1 607 phrases) :
       - le classifieur seul ;
       - combiné au LLM, si le fichier de prédictions du LLM est présent (produit sur Colab par
         eval_unfair.py --mode llm --echantillon tout) :
           * LLM ∩ classifieur : on garde un type prédit par le LLM seulement si le classifieur le prédit aussi ;
           * LLM filtré : on garde les types du LLM seulement si le classifieur juge la phrase abusive.
         Ces deux combinaisons sont fixées à l'avance (aucun réglage sur le test).

Tourne sur CPU en moins d'une minute. Lancement :
  python eval/train_unfair_classifier.py
  python eval/train_unfair_classifier.py --llm outputs/predictions/unfair_qwen2.5_14b_tout_n1607.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from projet44 import config  # noqa: E402
from projet44.tools.unfair_classifier import UNFAIR_TYPES  # noqa: E402

DATASET, CONFIG = "coastalcph/lex_glue", "unfair_tos"
DEFAULT_LLM = config.OUTPUT_DIR / "predictions" / "unfair_qwen2.5_14b_tout_n1607.json"


# ---------------------------------------------------------------- données

def load_split(split: str) -> list[dict]:
    """[{"text": ..., "labels": [noms de types]}] pour train / validation / test."""
    try:
        from datasets import load_dataset
        ds = load_dataset(DATASET, CONFIG, split=split)
        names = ds.features["labels"].feature.names
        return [{"text": r["text"], "labels": [names[i] for i in r["labels"]]} for r in ds]
    except Exception as exc:
        print(f"(chargement direct impossible : {type(exc).__name__} ; essai via les fichiers parquet du Hub)")
    import pandas as pd
    from huggingface_hub import HfApi, hf_hub_download
    for rev in ("main", "refs/convert/parquet"):
        try:
            files = HfApi().list_repo_files(DATASET, repo_type="dataset", revision=rev)
        except Exception:
            continue
        cand = [f for f in files if CONFIG in f and f"/{split}" in f and f.endswith(".parquet")] or \
               [f for f in files if CONFIG in f and split in f and f.endswith(".parquet")]
        if cand:
            df = pd.concat(pd.read_parquet(hf_hub_download(DATASET, f, repo_type="dataset", revision=rev))
                           for f in cand)
            return [{"text": t, "labels": [UNFAIR_TYPES[i] for i in ls]} for t, ls in zip(df["text"], df["labels"])]
    sys.exit(f"Impossible de télécharger UNFAIR-ToS ({split}). Vérifie ta connexion à huggingface.co.")


def to_matrix(data: list[dict]):
    import numpy as np
    return np.array([[t in d["labels"] for t in UNFAIR_TYPES] for d in data], dtype=int)


# ---------------------------------------------------------------- métriques

def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def evaluate(gold: list[list[str]], pred: list[list[str]]) -> dict:
    stats = {t: [0, 0, 0] for t in UNFAIR_TYPES}
    b = [0, 0, 0]
    for g, p in zip(gold, pred):
        g, p = set(g), set(p)
        for t in UNFAIR_TYPES:
            stats[t][0] += t in g and t in p
            stats[t][1] += t in p and t not in g
            stats[t][2] += t in g and t not in p
        b[0] += bool(g) and bool(p); b[1] += bool(p) and not g; b[2] += bool(g) and not p
    per = {t: prf(*stats[t]) for t in UNFAIR_TYPES}
    micro = prf(*(sum(s[i] for s in stats.values()) for i in range(3)))
    return {"par_type": per, "stats": stats, "micro": micro,
            "macro_f1": sum(f for _, _, f in per.values()) / len(per), "binaire": prf(*b), "binaire_stats": b}


def print_detail(title: str, res: dict):
    print(f"\n=== {title} ===")
    print(f"{'Type de clause abusive':26s}   P     R     F1   (TP/FP/FN)")
    for t in UNFAIR_TYPES:
        p, r, f = res["par_type"][t]
        print(f"{t:26s} {p:5.2f} {r:5.2f} {f:5.2f}   ({'/'.join(map(str, res['stats'][t]))})")
    print("-" * 64)
    print(f"{'MICRO':26s} {res['micro'][0]:5.2f} {res['micro'][1]:5.2f} {res['micro'][2]:5.2f}")
    print(f"{'MACRO (moyenne des 8 F1)':26s} {'':11s} {res['macro_f1']:5.2f}")
    bp, br, bf = res["binaire"]
    print(f"{'Abusive ? (oui / non)':26s} {bp:5.2f} {br:5.2f} {bf:5.2f}   ({'/'.join(map(str, res['binaire_stats']))})")


def best_threshold(y, scores) -> float:
    """Seuil qui maximise le F1 (sur la validation)."""
    best, best_f = 0.5, -1.0
    for th in [i / 100 for i in range(5, 96)]:
        pred = scores >= th
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
        f = prf(tp, fp, fn)[2]
        if f > best_f:
            best, best_f = th, f
    return best


# ---------------------------------------------------------------- programme

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", type=Path, default=DEFAULT_LLM, help="prédictions du LLM sur le test complet")
    args = ap.parse_args()

    import joblib
    import numpy as np
    from projet44.tools.unfair_ml import MODEL_PATH, build_model

    t0 = time.time()
    train, val, test = load_split("train"), load_split("validation"), load_split("test")
    for name, d in (("train", train), ("validation", val), ("test", test)):
        k = sum(bool(x["labels"]) for x in d)
        print(f"UNFAIR-ToS {name:10s} : {len(d):5d} phrases, dont {k} abusives ({k / len(d):.0%})")

    # 1. entraînement sur TRAIN
    model = build_model()
    model.fit([d["text"] for d in train], to_matrix(train))

    # 2. seuils sur VALIDATION
    pv, yv = model.predict_proba([d["text"] for d in val]), to_matrix(val)
    thresholds = {t: best_threshold(yv[:, i], pv[:, i]) for i, t in enumerate(UNFAIR_TYPES)}
    binary_threshold = best_threshold((yv.sum(1) > 0).astype(int), pv.max(1))
    print("\nSeuils choisis sur la validation : "
          + ", ".join(f"{t} {s:.2f}" for t, s in thresholds.items()) + f" | abusive ? {binary_threshold:.2f}")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "thresholds": thresholds, "binary_threshold": binary_threshold}, MODEL_PATH)

    # 3. TEST
    pt = model.predict_proba([d["text"] for d in test])
    gold = [d["labels"] for d in test]
    clf_pred = [[t for i, t in enumerate(UNFAIR_TYPES) if p[i] >= thresholds[t]] for p in pt]
    clf_unfair = [p.max() >= binary_threshold for p in pt]
    res = {"Classifieur appris seul": evaluate(gold, clf_pred)}

    llm_items = None
    if args.llm.exists():
        items = json.loads(args.llm.read_text(encoding="utf-8"))["items"]
        llm_items = {it["text"]: it["pred"] for it in items}
        missing = sum(d["text"] not in llm_items for d in test)
        if missing:
            print(f"\nAttention : {missing} phrases du test absentes du fichier LLM (comptées sans prédiction).")
        llm = [llm_items.get(d["text"], []) for d in test]
        res["LLM seul (14b)"] = evaluate(gold, llm)
        res["LLM ∩ classifieur"] = evaluate(gold, [[t for t in l if t in c] for l, c in zip(llm, clf_pred)])
        res["LLM filtré (classifieur : abusive ?)"] = evaluate(gold, [l if u else [] for l, u in zip(llm, clf_unfair)])
    else:
        print(f"\n(Prédictions du LLM introuvables : {args.llm}. Copie le fichier depuis ton Drive pour la "
              "comparaison avec le LLM.)")

    for title, r in res.items():
        print_detail(title + " — test complet", r)

    print("\n=== Résumé (test complet, 1 607 phrases) ===")
    print(f"{'Méthode':38s} {'micro-F1':>8s} {'macro-F1':>8s}   {'abusive ? P / R / F1':>22s}")
    print(f"{'Règles seules (rappel)':38s} {0.40:8.2f} {0.46:8.2f}   {'0.31 / 0.75 / 0.44':>22s}")
    for title, r in res.items():
        bp, br, bf = r["binaire"]
        print(f"{title:38s} {r['micro'][2]:8.2f} {r['macro_f1']:8.2f}   {f'{bp:.2f} / {br:.2f} / {bf:.2f}':>22s}")
    print(f"{'Référence LexGLUE (modèles fine-tunés)':38s} {0.95:8.2f} {0.80:8.2f}")
    print(f"\nDurée : {time.time() - t0:.0f} s | modèle enregistré : {MODEL_PATH}")

    out = config.OUTPUT_DIR / "predictions" / "unfair_classifieur_tout_n1607.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "seuils": thresholds, "seuil_binaire": binary_threshold,
        "resume": {k: {"micro": v["micro"], "macro_f1": v["macro_f1"], "binaire": v["binaire"]} for k, v in res.items()},
        "items": [{"text": d["text"], "gold": d["labels"], "pred_classifieur": c,
                   "pred_llm": (llm_items or {}).get(d["text"])} for d, c in zip(test, clf_pred)],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Prédictions enregistrées : {out}")


if __name__ == "__main__":
    main()
