"""Clausier de référence (RAG) : base vectorielle Chroma indexant des clauses CUAD par catégorie."""
import json
from functools import lru_cache
from pathlib import Path

from .. import config
from ..schemas import Reference

COLLECTION = "clausier"


@lru_cache(maxsize=1)
def _collection():
    import chromadb
    from chromadb.utils import embedding_functions
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=config.EMBEDDING_MODEL)
    return client.get_or_create_collection(COLLECTION, embedding_function=ef, metadata={"hnsw:space": "cosine"})


def index_available() -> bool:
    if not config.USE_RAG or not config.CHROMA_DIR.exists():   # index pas encore construit (étape 3) -> pas de RAG
        return False
    try:
        return _collection().count() > 0
    except Exception:
        return False


def build_index(jsonl_path: Path, batch: int = 256) -> int:
    """Indexe un fichier JSONL {id, category, text, source}. Renvoie le nombre de clauses indexées."""
    col = _collection()
    rows = [json.loads(line) for line in Path(jsonl_path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        col.upsert(ids=[r["id"] for r in chunk], documents=[r["text"] for r in chunk],
                   metadatas=[{"category": r["category"], "source": r["source"]} for r in chunk])
    return col.count()


def search(text: str, category: str, k: int = config.TOP_K_REFERENCES, exclude_source: str | None = None) -> list[Reference]:
    """Les k clauses de référence les plus proches, de la même catégorie (et d'un autre contrat)."""
    if not index_available():
        return []
    where = {"category": category}
    if exclude_source:
        where = {"$and": [{"category": category}, {"source": {"$ne": exclude_source}}]}
    res = _collection().query(query_texts=[text], n_results=k, where=where)
    out = []
    for i, doc, meta, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
        out.append(Reference(id=i, category=meta["category"], text=doc, source=meta["source"], score=round(1 - dist, 3)))
    return out


def exists(ref_id: str) -> bool:
    if not index_available():
        return False
    return bool(_collection().get(ids=[ref_id])["ids"])
