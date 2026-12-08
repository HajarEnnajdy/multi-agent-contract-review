# Projet 44 — Assistance à la rédaction et à la revue contractuelle

Système multi-agents (LangGraph + RAG) qui lit un contrat, détecte les clauses à risque,
les compare à des clauses standards, qualifie les déséquilibres et propose des reformulations
validées par un vérificateur puis par un humain.

## Agents

| Nœud LangGraph | Fichier | Rôle |
|---|---|---|
| ingest | `graph.py`, `ingestion/` | PDF/TXT → texte → sections avec positions |
| extract | `agents/extractor.py` | Agent 1 — Extracteur-Clauses (catégories CUAD) |
| compare | `agents/comparator.py` | Agent 2 — Comparateur-Standards (RAG Chroma) |
| detect | `agents/detector.py` | Agent 3 — Détecteur-Déséquilibres (règles + LLM) |
| draft | `agents/drafter.py` | Agent 4 — Rédacteur-Suggestions |
| critique | `agents/critic.py` | Agent 5 — Vérificateur (boucle de rétroaction) |
| human_review | `graph.py` | Validation humaine (`interrupt()`) |
| report | `agents/reporter.py` | Rapport JSON final |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate            # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
ollama pull qwen2.5:7b               # ou un autre modèle, à indiquer dans .env
```

## Utilisation

```bash
pytest -q                                            # tests (sans LLM)
python scripts/01_test_llm.py                        # vérifier Ollama
git clone https://github.com/TheAtticusProject/cuad data/raw/cuad
cd data/raw/cuad && unzip data.zip -d data && cd -   # Windows : décompresser à la main
python scripts/02_prepare_cuad.py                    # clausier + annotations de test
python scripts/03_build_index.py                     # base vectorielle Chroma
python scripts/analyze.py data/contrats/<fichier>.txt
python eval/eval_extraction.py --n 20                # évaluation de l'Extracteur
streamlit run app/streamlit_app.py                   # démo
```

Mode sans LLM (baseline, et tests sans GPU) : `LLM_BACKEND=none` dans `.env`.

Baseline mesurée en mode sans LLM sur les 102 contrats de test CUAD (15 catégories à risque) :
micro-F1 = 0,25 (P = 0,23, R = 0,28). C'est le score à battre avec le LLM.

## Données

- CUAD v1 — The Atticus Project, licence CC BY 4.0 (Hendrycks et al., 2021).
- LexGLUE (LEDGAR, UNFAIR-ToS) — Chalkidis et al., ACL 2022 (étapes suivantes du guide).

Ce système est une aide à la décision, pas un avis juridique.
