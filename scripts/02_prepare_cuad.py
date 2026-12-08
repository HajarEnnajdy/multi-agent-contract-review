"""Étape 2 : préparer les données CUAD.

Produit dans data/processed/ :
  - clausier.jsonl      : clauses annotées des contrats d'ENTRAÎNEMENT (pour le RAG)
  - gold_test.jsonl     : annotations des contrats de TEST (pour l'évaluation)
et dans data/contrats/ : quelques contrats de test en .txt pour essayer le système.

Le découpage train/test se fait au niveau du CONTRAT (le split officiel de CUAD) :
aucune clause d'un contrat de test ne doit se retrouver dans le clausier (sinon fuite).

Prérequis : git clone https://github.com/TheAtticusProject/cuad data/raw/cuad
            puis dézipper data/raw/cuad/data.zip dans data/raw/cuad/data/
Lancement : python scripts/02_prepare_cuad.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from projet44 import config  # noqa: E402

CUAD = config.RAW_DIR / "cuad" / "data"
N_DEMO_CONTRACTS = 10


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name)[:150]


def main():
    full = json.loads((CUAD / "CUADv1.json").read_text(encoding="utf-8"))["data"]
    test_titles = {d["title"] for d in json.loads((CUAD / "test.json").read_text(encoding="utf-8"))["data"]}
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    (config.DATA_DIR / "contrats").mkdir(parents=True, exist_ok=True)

    n_lib, n_gold, cats = 0, 0, Counter()
    demo = 0
    with open(config.PROCESSED_DIR / "clausier.jsonl", "w", encoding="utf-8") as lib, \
         open(config.PROCESSED_DIR / "gold_test.jsonl", "w", encoding="utf-8") as gold:
        for idx, doc in enumerate(full):
            title, para = doc["title"], doc["paragraphs"][0]
            is_test = title in test_titles
            if is_test and demo < N_DEMO_CONTRACTS:
                (config.DATA_DIR / "contrats" / f"{safe(title)}.txt").write_text(para["context"], encoding="utf-8")
                demo += 1
            for qa in para["qas"]:
                cat = qa["id"].split("__")[-1]
                for k, ans in enumerate(qa["answers"]):
                    text = ans["text"].strip()
                    if is_test:
                        gold.write(json.dumps({"contract": safe(title), "category": cat, "text": text,
                                               "start": ans["answer_start"]}) + "\n")
                        n_gold += 1
                    elif cat in config.RISK_CATEGORIES and len(text) > 40:
                        lib.write(json.dumps({"id": f"cuad{idx:03d}__{safe(cat)}__{k}", "category": cat,
                                              "text": text, "source": safe(title)}) + "\n")
                        n_lib += 1
                        cats[cat] += 1

    print(f"Contrats : {len(full)} au total, {len(test_titles)} de test")
    print(f"Clausier (train, catégories à risque) : {n_lib} clauses")
    for c, n in cats.most_common():
        print(f"   {n:5d}  {c}")
    print(f"Annotations de test : {n_gold}")
    print(f"{demo} contrats de démonstration écrits dans data/contrats/")


if __name__ == "__main__":
    main()
