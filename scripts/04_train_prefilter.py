"""Entraîne le pré-filtre appris (TF-IDF + régression logistique) sur les contrats d'ENTRAÎNEMENT de CUAD.

Pourquoi : les mots-clés écrits à la main plafonnent le rappel. Un classifieur appris sur les 408 contrats
d'entraînement reconnaît les formulations variées des juristes, sans jamais voir les contrats de test.

Méthode :
  1. chaque contrat d'entraînement est découpé en sections (même découpage que le système) ;
  2. chaque section reçoit les catégories dont une annotation des juristes tombe dedans ;
  3. on met de côté 20 % des contrats d'entraînement (validation) pour CHOISIR LE SEUIL de probabilité,
     sans toucher au test ;
  4. on réentraîne sur 100 % des contrats d'entraînement et on enregistre le modèle avec ce seuil.

Tourne sur CPU en quelques minutes. Lancement : python scripts/04_train_prefilter.py
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.multiclass import OneVsRestClassifier  # noqa: E402

from projet44 import config  # noqa: E402
from projet44.ingestion.segmenter import segment  # noqa: E402
from projet44.tools.rules import candidate_categories as keyword_categories  # noqa: E402

CATS = config.RISK_CATEGORIES
MAX_CALLS = 25          # budget : appels LLM moyens par contrat qu'on accepte au maximum
SEED = 0


def load_train():
    """Contrats d'entraînement : [(texte, [(catégorie, début, fin), ...]), ...]."""
    cuad = config.RAW_DIR / "cuad" / "data"
    full = json.loads((cuad / "CUADv1.json").read_text(encoding="utf-8"))["data"]
    test_titles = {d["title"] for d in json.loads((cuad / "test.json").read_text(encoding="utf-8"))["data"]}
    out = []
    for doc in full:
        if doc["title"] in test_titles:
            continue
        p = doc["paragraphs"][0]
        spans = []
        for qa in p["qas"]:
            cat = qa["id"].split("__")[-1]
            if cat in CATS:
                spans += [(cat, a["answer_start"], a["answer_start"] + len(a["text"])) for a in qa["answers"]]
        out.append((p["context"], spans))
    return out


def to_sections(contracts):
    """Une ligne par section : (texte, catégories présentes), plus les annotations rattachées aux sections."""
    X, Y, per_contract = [], [], []
    for text, spans in contracts:
        secs = segment(text)
        rows = []
        for s in secs:
            labels = {c for c, a, b in spans if s.start <= a < s.end}
            X.append(s.text); Y.append(sorted(labels)); rows.append((s.text, labels))
        # annotations -> section où elles commencent
        ann = [(c, next((i for i, s in enumerate(secs) if s.start <= a < s.end), None)) for c, a, b in spans]
        per_contract.append((rows, ann))
    return X, Y, per_contract


def fit(X, Y):
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=60000, sublinear_tf=True,
                          lowercase=True, strip_accents="unicode")
    Xv = vec.fit_transform(X)
    Ybin = [[int(c in y) for c in CATS] for y in Y]
    clf = OneVsRestClassifier(LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000))
    clf.fit(Xv, Ybin)
    return vec, clf


def evaluate(vec, clf, per_contract, thr, mode):
    """Plafond de rappel (annotations dont la section est signalée) et coût (sections envoyées au LLM)."""
    hit = tot = calls = 0
    for rows, ann in per_contract:
        texts = [t for t, _ in rows]
        proba = clf.predict_proba(vec.transform(texts)) if texts else []
        cands = []
        for (t, _), p in zip(rows, proba):
            learned = {c for c, v in zip(CATS, p) if v >= thr}
            kw = set(keyword_categories(t)) & set(CATS)
            cands.append(learned | kw if mode == "hybrid" else learned)
        calls += sum(1 for c in cands if c)
        for c, i in ann:
            tot += 1
            hit += int(i is not None and c in cands[i])
    return hit / tot, calls / len(per_contract)


def main():
    contracts = load_train()
    random.Random(SEED).shuffle(contracts)
    n_val = len(contracts) // 5
    val, tr = contracts[:n_val], contracts[n_val:]
    print(f"Contrats d'entraînement : {len(contracts)} (dont {n_val} mis de côté pour choisir le seuil)")

    Xtr, Ytr, _ = to_sections(tr)
    _, _, val_pc = to_sections(val)
    vec, clf = fit(Xtr, Ytr)

    # mots-clés seuls, pour comparaison
    kw_hit = kw_tot = kw_calls = 0
    for rows, ann in val_pc:
        cands = [set(keyword_categories(t)) & set(CATS) for t, _ in rows]
        kw_calls += sum(1 for c in cands if c)
        for c, i in ann:
            kw_tot += 1; kw_hit += int(i is not None and c in cands[i])
    print(f"\nValidation — mots-clés seuls : plafond {kw_hit / kw_tot:.0%}, {kw_calls / len(val_pc):.1f} appels/contrat")
    print("\nValidation — mode hybride (mots-clés + classifieur) :")
    print(" seuil  plafond  appels/contrat")
    best = None
    for thr in [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]:
        ceil, cost = evaluate(vec, clf, val_pc, thr, "hybrid")
        print(f"  {thr:.1f}    {ceil:5.0%}      {cost:5.1f}")
        if cost <= MAX_CALLS:
            best = (thr, ceil, cost)          # on garde le seuil le plus bas qui respecte le budget
    thr = best[0] if best else 0.9
    if best:
        print(f"\nSeuil retenu : {thr} (plafond {best[1]:.0%} pour {best[2]:.1f} appels/contrat en validation)")
    else:
        print(f"\nAucun seuil ne respecte le budget de {MAX_CALLS} appels : seuil {thr} par défaut")

    X, Y, _ = to_sections(contracts)          # réentraînement sur 100 % des contrats d'entraînement
    vec, clf = fit(X, Y)
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vec, "classifier": clf, "categories": CATS, "threshold": thr},
                config.PROCESSED_DIR / "prefilter.joblib")
    print(f"Modèle enregistré dans {config.PROCESSED_DIR / 'prefilter.joblib'}")


if __name__ == "__main__":
    main()
