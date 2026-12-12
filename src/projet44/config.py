"""Configuration centrale du projet (lue depuis les variables d'environnement / .env)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # python-dotenv est optionnel
    pass

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = ROOT / "outputs"
CHROMA_DIR = DATA_DIR / "chroma"

# "ollama" = vrai LLM local ; "none" = mode sans LLM (règles + mots-clés), utile pour tester
# le graphe sans GPU et comme baseline dans les ablations.
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1024"))   # longueur max d'une réponse du LLM
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "300"))         # délai max d'un appel au LLM (secondes)
VERBOSE = os.getenv("VERBOSE", "1") == "1"                 # afficher la progression en direct
PREFILTER = os.getenv("PREFILTER", "hybrid")             # keywords | learned | hybrid (voir tools/prefilter.py)
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v2")       # v2 = descriptions courtes ; v3 = officielles + exemples
USE_RAG = os.getenv("USE_RAG", "1") == "1"          # 0 = désactiver le RAG (ablation)
MAX_CRITIQUE_ITERATIONS = int(os.getenv("MAX_CRITIQUE_ITERATIONS", "3"))
TOP_K_REFERENCES = int(os.getenv("TOP_K_REFERENCES", "3"))
# Seuils d'écart (deviation) au-delà desquels le Détecteur ajoute +1 au score des règles.
# RAG : calibré sur eval/eval_comparator.py (613 clauses de test : seulement 7 dépassent 0,6 ; ~0,45 isole le tiers le plus éloigné).
DEVIATION_THRESHOLD_RAG = float(os.getenv("DEVIATION_THRESHOLD_RAG", "0.45"))
DEVIATION_THRESHOLD_LLM = float(os.getenv("DEVIATION_THRESHOLD_LLM", "0.6"))

# Catégories CUAD (noms exacts tels qu'ils apparaissent dans CUADv1.json).
ALL_CATEGORIES = [
    "Document Name", "Parties", "Agreement Date", "Effective Date", "Expiration Date", "Renewal Term",
    "Notice Period To Terminate Renewal", "Governing Law", "Most Favored Nation", "Non-Compete", "Exclusivity",
    "No-Solicit Of Customers", "Competitive Restriction Exception", "No-Solicit Of Employees", "Non-Disparagement",
    "Termination For Convenience", "Rofr/Rofo/Rofn", "Change Of Control", "Anti-Assignment", "Revenue/Profit Sharing",
    "Price Restrictions", "Minimum Commitment", "Volume Restriction", "Ip Ownership Assignment", "Joint Ip Ownership",
    "License Grant", "Non-Transferable License", "Affiliate License-Licensor", "Affiliate License-Licensee",
    "Unlimited/All-You-Can-Eat-License", "Irrevocable Or Perpetual License", "Source Code Escrow",
    "Post-Termination Services", "Audit Rights", "Uncapped Liability", "Cap On Liability", "Liquidated Damages",
    "Warranty Duration", "Insurance", "Covenant Not To Sue", "Third Party Beneficiary",
]

# Sous-ensemble sur lequel on concentre l'analyse de risque (commence petit, élargis ensuite).
RISK_CATEGORIES = [
    "Termination For Convenience", "Uncapped Liability", "Cap On Liability", "Non-Compete", "Exclusivity",
    "Change Of Control", "Anti-Assignment", "Ip Ownership Assignment", "Liquidated Damages",
    "Most Favored Nation", "Renewal Term", "Governing Law", "Minimum Commitment", "Audit Rights", "Insurance",
]

# Catégories qu'on s'attend à trouver dans la plupart des contrats commerciaux (pour signaler les absences).
EXPECTED_CATEGORIES = ["Governing Law", "Cap On Liability", "Anti-Assignment", "Insurance"]
