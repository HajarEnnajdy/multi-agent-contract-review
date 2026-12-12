"""Évaluation du Comparateur-Standards (la partie RAG : la recherche des clauses de référence).

Question mesurée : quand on cherche des clauses « proches » dans le clausier, retrouve-t-on des
clauses du MÊME TYPE ? Si oui, les références données au LLM sont pertinentes, et la comparaison a du sens.

On utilise les clauses annotées des contrats de TEST de CUAD (gold_test.jsonl). Elles ne sont pas dans le
clausier, qui ne contient que des contrats d'entraînement : il n'y a donc pas de fuite.

Trois tests :

  A. Recherche SANS filtre de catégorie (le test le plus dur).
     On cherche les 10 clauses les plus proches dans TOUT le clausier, puis on regarde leur catégorie.
       - Hit@1  : la 1re référence est-elle de la bonne catégorie ?
       - P@3    : parmi les 3 premières, quelle proportion est de la bonne catégorie ?
       - Hit@3  : au moins une des 3 premières est-elle de la bonne catégorie ?
       - MRR    : 1 / rang de la 1re référence correcte (1 = en tête ; 0 si absente du top 10).
     Comparé à deux baselines : le hasard, et TF-IDF (mots en commun, sans « sens »).

  B. Recherche AVEC filtre (ce que fait vraiment le Comparateur).
     La catégorie est imposée, donc les 3 références sont forcément du bon type.
     On mesure le score de similarité de la meilleure référence (0 à 1). Sans LLM, le Comparateur
     calcule l'écart (deviation) = 1 − ce score : on regarde donc aussi la distribution de cet écart.

  C. Le score distingue-t-il le bon type ? (AUC)
     Pour chaque clause, on compare le meilleur score dans SA catégorie au meilleur score dans une
     AUTRE catégorie tirée au hasard. AUC = proportion de cas où la bonne catégorie gagne
     (0,5 = le score ne veut rien dire ; 1 = il distingue parfaitement).

Tout tourne sur CPU, sans LLM (seulement le modèle d'embeddings). Il faut avoir construit l'index (étape 3).

Lancement :
  python eval/eval_comparator.py               # 50 clauses max par catégorie (environ 700 clauses)
  python eval/eval_comparator.py --par-cat 0   # toutes les clauses de test
"""
import argparse
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from projet44 import config  # noqa: E402

K = 10          # profondeur de recherche pour le test A (pour le MRR)
MIN_LEN = 40    # même filtre que pour le clausier (scripts/02_prepare_cuad.py)


# ---------------------------------------------------------------- données

def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_queries(par_cat: int, seed: int) -> list[dict]:
    """Clauses de test des catégories à risque, au plus `par_cat` par catégorie (0 = toutes)."""
    gold = [g for g in load_jsonl(config.PROCESSED_DIR / "gold_test.jsonl")
            if g["category"] in config.RISK_CATEGORIES and len(g["text"].strip()) > MIN_LEN]
    by_cat = defaultdict(list)
    for g in gold:
        by_cat[g["category"]].append(g)
    rng = random.Random(seed)
    out = []
    for cat in config.RISK_CATEGORIES:
        rows = by_cat.get(cat, [])
        if par_cat and len(rows) > par_cat:
            rows = rng.sample(rows, par_cat)
        out.extend(rows)
    return out


# ---------------------------------------------------------------- métriques

def rank_metrics(true_cat: str, ranked_cats: list[str]) -> dict:
    hits = [c == true_cat for c in ranked_cats]
    first = next((i for i, h in enumerate(hits) if h), None)
    return {"hit1": float(bool(hits[:1] and hits[0])),
            "p3": sum(hits[:3]) / 3,
            "hit3": float(any(hits[:3])),
            "mrr": 0.0 if first is None else 1 / (first + 1)}


def mean_by_cat(rows: list[dict], key: str) -> tuple[dict, float, float]:
    """(moyenne par catégorie, moyenne micro, moyenne macro)"""
    per = defaultdict(list)
    for r in rows:
        per[r["category"]].append(r[key])
    per_mean = {c: statistics.mean(v) for c, v in per.items()}
    micro = statistics.mean(r[key] for r in rows) if rows else 0.0
    macro = statistics.mean(per_mean.values()) if per_mean else 0.0
    return per_mean, micro, macro


def random_baseline(lib: list[dict], queries: list[dict]) -> float:
    """Hit@1 / P@3 attendus si on tirait les références au hasard dans le clausier."""
    freq = defaultdict(int)
    for r in lib:
        freq[r["category"]] += 1
    return statistics.mean(freq[q["category"]] / len(lib) for q in queries)


# ---------------------------------------------------------------- recherches

def tfidf_ranked(lib: list[dict], queries: list[dict]) -> list[list[str]]:
    """Baseline TF-IDF : les K clauses du clausier qui partagent le plus de mots avec la requête."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
    X = vec.fit_transform([r["text"] for r in lib])
    Q = vec.transform([q["text"] for q in queries])
    sims = (Q @ X.T).toarray()
    top = np.argsort(-sims, axis=1)[:, :K]
    return [[lib[j]["category"] for j in row] for row in top]


def chroma_unfiltered(col, queries: list[dict], batch: int = 64) -> list[list[str]]:
    out = []
    for i in range(0, len(queries), batch):
        res = col.query(query_texts=[q["text"] for q in queries[i:i + batch]], n_results=K,
                        include=["metadatas"])
        out.extend([[m["category"] for m in metas] for metas in res["metadatas"]])
    return out


def chroma_best_score(col, texts: list[str], categories: list[str]) -> list[float]:
    """Meilleur score (1 − distance cosinus) de chaque texte, restreint à la catégorie donnée."""
    by_cat = defaultdict(list)
    for i, c in enumerate(categories):
        by_cat[c].append(i)
    scores = [0.0] * len(texts)
    for cat, idx in by_cat.items():
        for j in range(0, len(idx), 64):
            part = idx[j:j + 64]
            res = col.query(query_texts=[texts[i] for i in part], n_results=1,
                            where={"category": cat}, include=["distances"])
            for i, d in zip(part, res["distances"]):
                scores[i] = 1 - d[0] if d else 0.0
    return scores


# ---------------------------------------------------------------- affichage

def short(cat: str) -> str:
    return cat if len(cat) <= 26 else cat[:25] + "."


def print_table(queries, emb_rows, tfidf_rows, own_scores):
    print(f"\n{'Catégorie':27s} {'n':>4s} | {'Hit@1':>6s} {'P@3':>6s} {'Hit@3':>6s} {'MRR':>6s} | "
          f"{'TF-IDF Hit@1':>12s} | {'score B':>7s}")
    print("-" * 92)
    per = {k: mean_by_cat(emb_rows, k)[0] for k in ("hit1", "p3", "hit3", "mrr")}
    tf = mean_by_cat(tfidf_rows, "hit1")[0]
    sc_rows = [{"category": q["category"], "s": s} for q, s in zip(queries, own_scores)]
    sc = mean_by_cat(sc_rows, "s")[0]
    n = defaultdict(int)
    for q in queries:
        n[q["category"]] += 1
    for cat in config.RISK_CATEGORIES:
        if cat not in n:
            continue
        print(f"{short(cat):27s} {n[cat]:4d} | {per['hit1'][cat]:6.2f} {per['p3'][cat]:6.2f} "
              f"{per['hit3'][cat]:6.2f} {per['mrr'][cat]:6.2f} | {tf[cat]:12.2f} | {sc[cat]:7.2f}")
    print("-" * 92)
    for label, idx in (("MICRO (toutes les clauses)", 1), ("MACRO (moyenne des catégories)", 2)):
        vals = [mean_by_cat(emb_rows, k)[idx] for k in ("hit1", "p3", "hit3", "mrr")]
        print(f"{label:32s} | {vals[0]:6.2f} {vals[1]:6.2f} {vals[2]:6.2f} {vals[3]:6.2f} | "
              f"{mean_by_cat(tfidf_rows, 'hit1')[idx]:12.2f} | {mean_by_cat(sc_rows, 's')[idx]:7.2f}")


def histogram(values: list[float], bins=(0.0, 0.2, 0.4, 0.6, 0.8, 1.01)) -> list[tuple[str, int]]:
    out = []
    for lo, hi in zip(bins, bins[1:]):
        out.append((f"{lo:.1f}-{min(hi, 1.0):.1f}", sum(lo <= v < hi for v in values)))
    return out


# ---------------------------------------------------------------- programme

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--par-cat", type=int, default=50, help="clauses max par catégorie (0 = toutes)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if not config.CHROMA_DIR.exists():
        sys.exit("Index Chroma introuvable : lance d'abord python scripts/03_build_index.py")
    from projet44.tools import vector_store
    col = vector_store._collection()
    if col.count() == 0:
        sys.exit("Index Chroma vide : lance d'abord python scripts/03_build_index.py")

    lib = load_jsonl(config.PROCESSED_DIR / "clausier.jsonl")
    queries = load_queries(args.par_cat, args.seed)
    lib_sources = {r["source"] for r in lib}
    leaks = sum(q["contract"] in lib_sources for q in queries)
    print(f"Clausier : {col.count()} clauses indexées | requêtes : {len(queries)} clauses de test "
          f"({len({q['contract'] for q in queries})} contrats) | contrats de test présents dans le clausier : {leaks}")
    print(f"Modèle d'embeddings : {config.EMBEDDING_MODEL}")

    t0 = time.time()
    print("\n[A] Recherche sans filtre (embeddings)...")
    emb_ranked = chroma_unfiltered(col, queries)
    print("[A] Baseline TF-IDF...")
    tfidf_ranked_cats = tfidf_ranked(lib, queries)
    print("[B] Meilleur score dans la bonne catégorie...")
    own = chroma_best_score(col, [q["text"] for q in queries], [q["category"] for q in queries])
    print("[C] Meilleur score dans une autre catégorie (tirée au hasard)...")
    rng = random.Random(args.seed + 1)
    present = sorted({r["category"] for r in lib})
    other_cats = [rng.choice([c for c in present if c != q["category"]]) for q in queries]
    other = chroma_best_score(col, [q["text"] for q in queries], other_cats)
    duration = time.time() - t0

    emb_rows = [{"category": q["category"], **rank_metrics(q["category"], r)} for q, r in zip(queries, emb_ranked)]
    tf_rows = [{"category": q["category"], **rank_metrics(q["category"], r)} for q, r in zip(queries, tfidf_ranked_cats)]

    print_table(queries, emb_rows, tf_rows, own)

    rnd = random_baseline(lib, queries)
    tf_micro = {k: mean_by_cat(tf_rows, k)[1] for k in ("hit1", "p3", "hit3", "mrr")}
    em_micro = {k: mean_by_cat(emb_rows, k)[1] for k in ("hit1", "p3", "hit3", "mrr")}
    print("\n=== A. Recherche sans filtre : les références sont-elles du bon type ? (micro) ===")
    print(f"{'':22s} {'Hit@1':>6s} {'P@3':>6s} {'Hit@3':>6s} {'MRR':>6s}")
    print(f"{'Hasard':22s} {rnd:6.2f} {rnd:6.2f} {1 - (1 - rnd) ** 3:6.2f} {'-':>6s}")
    print(f"{'TF-IDF (mots)':22s} {tf_micro['hit1']:6.2f} {tf_micro['p3']:6.2f} {tf_micro['hit3']:6.2f} {tf_micro['mrr']:6.2f}")
    print(f"{'Embeddings (RAG)':22s} {em_micro['hit1']:6.2f} {em_micro['p3']:6.2f} {em_micro['hit3']:6.2f} {em_micro['mrr']:6.2f}")

    dev = [1 - s for s in own]
    print("\n=== B. Recherche avec filtre (ce que fait le Comparateur) ===")
    print(f"Score de la meilleure référence : moyenne {statistics.mean(own):.2f} | "
          f"médiane {statistics.median(own):.2f} | min {min(own):.2f} | max {max(own):.2f}")
    print(f"Quasi-doublons (score >= 0,95, clause presque identique dans un autre contrat) : "
          f"{sum(s >= 0.95 for s in own)} / {len(own)}")
    print("Écart sans LLM (deviation = 1 - score) :")
    for label, cnt in histogram(dev):
        print(f"   {label}  {cnt:5d}  {'#' * round(50 * cnt / len(dev))}")

    auc = statistics.mean(1.0 if o > x else 0.5 if o == x else 0.0 for o, x in zip(own, other))
    print("\n=== C. Le score distingue-t-il le bon type ? ===")
    print(f"Score moyen dans la bonne catégorie : {statistics.mean(own):.2f} | "
          f"dans une autre catégorie : {statistics.mean(other):.2f}")
    print(f"AUC = {auc:.2f}   (0,50 = hasard ; 1,00 = distingue parfaitement)")
    print(f"\nDurée : {duration:.0f} s")

    out_dir = config.OUTPUT_DIR / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"comparator_n{len(queries)}.json"
    out.write_text(json.dumps({
        "meta": {"n": len(queries), "par_cat": args.par_cat, "seed": args.seed,
                 "embedding_model": config.EMBEDDING_MODEL, "k": K, "duree_s": round(duration)},
        "resume": {"hasard": rnd, "tfidf": tf_micro, "embeddings": em_micro,
                   "score_moyen_bonne_cat": statistics.mean(own), "score_moyen_autre_cat": statistics.mean(other),
                   "auc": auc},
        "requetes": [{"contract": q["contract"], "category": q["category"], "text": q["text"][:300],
                      "top_embeddings": er, "top_tfidf": tr, "score_bonne_cat": s, "autre_cat": oc, "score_autre_cat": so}
                     for q, er, tr, s, oc, so in zip(queries, emb_ranked, tfidf_ranked_cats, own, other_cats, other)],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Résultats sauvegardés : {out}")


if __name__ == "__main__":
    main()
