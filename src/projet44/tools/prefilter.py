"""Pré-filtre : décide quelles catégories chercher dans chaque section avant d'appeler le LLM.

Trois modes (réglage PREFILTER dans .env) :
  - "keywords" : mots-clés écrits à la main (tools/rules.py) ;
  - "learned"  : classifieur appris sur les contrats d'ENTRAÎNEMENT de CUAD (TF-IDF + régression logistique) ;
  - "hybrid"   : union des deux (par défaut) -> le LLM voit une section si l'un OU l'autre la signale.

Le classifieur est créé par scripts/04_train_prefilter.py et enregistré dans data/processed/prefilter.joblib.
"""
from functools import lru_cache

from .. import config
from .rules import candidate_categories as keyword_categories

MODEL_PATH = config.PROCESSED_DIR / "prefilter.joblib"


@lru_cache(maxsize=1)
def _model():
    if not MODEL_PATH.exists():
        return None
    import joblib
    return joblib.load(MODEL_PATH)   # dict : vectorizer, classifier, categories, threshold


def learned_available() -> bool:
    return _model() is not None


def learned_scores(texts: list[str]) -> list[dict[str, float]]:
    """Probabilité de chaque catégorie, pour chaque texte."""
    m = _model()
    if m is None or not texts:
        return [{} for _ in texts]
    proba = m["classifier"].predict_proba(m["vectorizer"].transform(texts))
    return [dict(zip(m["categories"], row)) for row in proba]


def candidates(text: str, threshold: float | None = None) -> list[str]:
    """Catégories à chercher dans cette section (limitées aux catégories à risque)."""
    mode = config.PREFILTER
    cats: set[str] = set()
    if mode in ("keywords", "hybrid") or not learned_available():
        cats |= set(keyword_categories(text))
    if mode in ("learned", "hybrid") and learned_available():
        thr = _model()["threshold"] if threshold is None else threshold
        scores = learned_scores([text])[0]
        cats |= {c for c, p in scores.items() if p >= thr}
    return [c for c in config.RISK_CATEGORIES if c in cats]
