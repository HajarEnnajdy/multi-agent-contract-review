"""Classifieur appris pour les clauses abusives (UNFAIR-ToS) : TF-IDF + régression logistique.

Un classifieur par type de clause abusive (8 types). Les seuils de décision sont choisis sur la partie
VALIDATION d'UNFAIR-ToS (jamais sur le test). Le modèle est entraîné par eval/train_unfair_classifier.py
et enregistré dans data/processed/unfair_clf.joblib.
"""
from functools import lru_cache

from .. import config
from .unfair_classifier import UNFAIR_TYPES

MODEL_PATH = config.PROCESSED_DIR / "unfair_clf.joblib"


def build_model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.multiclass import OneVsRestClassifier
    from sklearn.pipeline import FeatureUnion, Pipeline
    features = FeatureUnion([
        ("mots", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("caracteres", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True)),
    ])
    clf = OneVsRestClassifier(LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000))
    return Pipeline([("tfidf", features), ("clf", clf)])


@lru_cache(maxsize=1)
def load():
    import joblib
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)   # {"model", "thresholds", "binary_threshold"}


def available() -> bool:
    return load() is not None


def probabilities(texts: list[str]) -> list[dict[str, float]]:
    bundle = load()
    probs = bundle["model"].predict_proba(texts)
    return [{t: float(p[i]) for i, t in enumerate(UNFAIR_TYPES)} for p in probs]


def classify(text: str) -> list[str]:
    """Types de clauses abusives prédits pour une phrase (liste vide = équitable)."""
    bundle = load()
    if bundle is None:
        return []
    p = probabilities([text])[0]
    return [t for t in UNFAIR_TYPES if p[t] >= bundle["thresholds"][t]]


def is_unfair(text: str) -> bool:
    bundle = load()
    return bundle is not None and max(probabilities([text])[0].values()) >= bundle["binary_threshold"]
