"""Évaluation du Rédacteur-Suggestions et du Vérificateur (la boucle de rétroaction).

Question mesurée : les clauses proposées sont-elles meilleures que les originales, et le Vérificateur
a-t-il raison quand il les accepte ou les rejette ?

On prend N clauses RISQUÉES des contrats de TEST de CUAD : des clauses annotées dont les règles du Détecteur
signalent un déséquilibre (score > 0). La sélection ne dépend donc pas du LLM : elle est identique d'un
modèle à l'autre. Les clauses sont réparties entre les catégories (tirage tour à tour, graine fixe).

Pour chaque clause, on fait tourner la vraie chaîne d'agents : Comparateur -> Détecteur -> puis la boucle
Rédacteur -> Vérificateur (au plus MAX_CRITIQUE_ITERATIONS tours), exactement comme dans le graphe.

Deux temps :

  1. Mesures AUTOMATIQUES (ce script, sur Colab avec le LLM) :
       - taux de suggestions validées par le Vérificateur au 1er essai et à la fin, nombre de tours ;
       - motifs de rejet (identique, références inventées, chiffres inventés, déséquilibre non réduit, juge LLM) ;
       - score des règles avant -> après (le déséquilibre détecté diminue-t-il ?) ;
       - espaces réservés ([AMOUNT], [NUMBER] days...) et ressemblance avec l'original.
     Il écrit aussi un fichier CSV « à noter » (une ligne par clause).

  2. Notation HUMAINE (toi, dans Excel), puis calcul :
       Remplis les colonnes 0/1 du CSV, puis :
         python eval/eval_drafter.py --noter outputs/predictions/redacteur_..._a_noter.csv
       -> part des bonnes suggestions, et accord entre le Vérificateur et toi
          (trop strict = rejette une bonne suggestion ; trop laxiste = accepte une mauvaise).

Lancement :
  python eval/eval_drafter.py --n 30              # avec le LLM (Colab, 14b : environ 30 à 60 min)
  python eval/eval_drafter.py --n 30 --sans-llm   # baseline : modèles de clauses fixes (quelques secondes)
"""
import argparse
import csv
import difflib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

MIN_LEN, MAX_LEN = 80, 1500
PLACEHOLDER = re.compile(r"\[[A-Z][A-Z _/-]*\]")
HUMAN_COLS = ["objet_conserve", "plus_equilibree", "redaction_correcte", "commentaire"]


# ---------------------------------------------------------------- sélection des clauses

def select_clauses(n: int, seed: int) -> list[dict]:
    import random
    from projet44 import config
    from projet44.tools.rules import apply_rules
    gold = [json.loads(l) for l in (config.PROCESSED_DIR / "gold_test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    by_cat = defaultdict(list)
    seen = set()
    for g in gold:
        text = g["text"].strip()
        key = (g["contract"], g["category"], text[:100])
        if (g["category"] in config.RISK_CATEGORIES and MIN_LEN < len(text) < MAX_LEN
                and key not in seen and apply_rules(g["category"], text)[2] > 0):
            seen.add(key)
            by_cat[g["category"]].append({**g, "text": text})
    rng = random.Random(seed)
    for rows in by_cat.values():
        rng.shuffle(rows)
    cats = [c for c in config.RISK_CATEGORIES if by_cat[c]]
    out, i = [], 0
    while len(out) < n and any(by_cat[c] for c in cats):          # tour à tour entre les catégories
        c = cats[i % len(cats)]
        if by_cat[c]:
            out.append(by_cat[c].pop())
        i += 1
    return out


# ---------------------------------------------------------------- une clause dans la chaîne d'agents

def problem_kind(p: str) -> str:
    if p.startswith("La suggestion est identique"):
        return "identique à l'original"
    if p.startswith("Références inexistantes"):
        return "références inventées"
    if p.startswith("Chiffres absents"):
        return "chiffres inventés"
    if p.startswith("Le déséquilibre ne diminue pas"):
        return "déséquilibre non réduit"
    if p.startswith("La suggestion ne reprend que") or p.startswith("Aucune réécriture proposée"):
        return "objet perdu (texte générique)"
    if p.startswith("Chiffres de l'original remplacés"):
        return "chiffres convenus remplacés"
    if p.startswith("Fausse réciprocité"):
        return "fausse réciprocité"
    if p.startswith("Espaces réservés non autorisés"):
        return "espaces réservés non autorisés"
    if p.startswith("La clause n'est pas réciproque"):
        return "« déjà équilibrée » refusé"
    return "rejet du juge LLM"


def run_one(idx: int, g: dict) -> dict:
    from projet44 import config
    from projet44.agents.comparator import comparator_node
    from projet44.agents.critic import critic_node
    from projet44.agents.detector import detector_node
    from projet44.agents.drafter import drafter_node
    from projet44.schemas import Clause
    from projet44.tools.rules import apply_rules

    cid = f"E{idx:02d}"
    clause = Clause(id=cid, category=g["category"], text=g["text"], section_id="S0",
                    start=g.get("start", 0), end=g.get("start", 0) + len(g["text"]), confidence=1.0, method="gold")
    state = {"contract_id": g["contract"], "raw_text": g["text"], "sections": [], "clauses": [clause],
             "suggestions": {}, "critiques": {}, "iterations": 0, "log": []}
    state.update(comparator_node(state))
    state.update(detector_node(state))
    risk = state["risks"][cid]

    history = []
    for _ in range(config.MAX_CRITIQUE_ITERATIONS):
        state.update(drafter_node(state))
        state.update(critic_node(state))
        s, c = state["suggestions"][cid], state["critiques"][cid]
        history.append({"proposee": s.proposed, "statut": c.status, "problemes": c.problems,
                        "modele_fixe": "mode sans LLM" in s.rationale,
                        "sans_changement": getattr(s, "no_change", False)})
        if c.status == "ok":
            break

    final = state["suggestions"][cid]
    _, _, before = apply_rules(g["category"], g["text"])
    _, _, after = apply_rules(g["category"], final.proposed)
    return {
        "id": cid, "contrat": g["contract"], "categorie": g["category"], "originale": g["text"],
        "niveau_risque": risk.level, "justification": risk.justification,
        "ecart": state["comparisons"][cid].deviation, "methode_ecart": state["comparisons"][cid].method,
        "references": [r.id for r in state["comparisons"][cid].references],
        "proposee": final.proposed, "explication": final.rationale, "references_citees": final.reference_ids,
        "sans_changement": getattr(final, "no_change", False),
        "verdict_final": state["critiques"][cid].status, "tours": len(history), "historique": history,
        "score_regles_avant": before, "score_regles_apres": after,
        "espaces_reserves": len(PLACEHOLDER.findall(final.proposed)),
        "ressemblance": round(difflib.SequenceMatcher(None, g["text"], final.proposed).ratio(), 3),
    }


# ---------------------------------------------------------------- résumé automatique

def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    first_ok = sum(r["historique"][0]["statut"] == "ok" for r in rows)
    final_ok = sum(r["verdict_final"] == "ok" for r in rows)
    kinds = Counter(problem_kind(p) for r in rows for h in r["historique"] for p in h["problemes"])
    attempts = sum(len(r["historique"]) for r in rows)
    fixed = sum(any(h["modele_fixe"] for h in r["historique"]) for r in rows)
    reduced = sum(r["score_regles_apres"] < r["score_regles_avant"] for r in rows)
    return {
        "n": n, "valides_1er_essai": first_ok, "valides_final": final_ok,
        "tours_moyens": round(sum(r["tours"] for r in rows) / n, 2), "essais_total": attempts,
        "motifs_rejet": dict(kinds.most_common()),
        "score_regles_avant_moyen": round(sum(r["score_regles_avant"] for r in rows) / n, 2),
        "score_regles_apres_moyen": round(sum(r["score_regles_apres"] for r in rows) / n, 2),
        "desequilibre_reduit": reduced,
        "avec_espaces_reserves": sum(r["espaces_reserves"] > 0 for r in rows),
        "ressemblance_moyenne": round(sum(r["ressemblance"] for r in rows) / n, 3),
        "repli_modele_fixe": fixed,
        "laissees_telles_quelles": sum(r.get("sans_changement", False) for r in rows),
    }


def print_summary(s: dict, rows: list[dict]):
    n = s["n"]
    pct = lambda k: f"{s[k]:3d} / {n}  ({100 * s[k] / n:.0f} %)"  # noqa: E731
    print("\n=== Vérificateur : verdicts ===")
    print(f"Validées au 1er essai          : {pct('valides_1er_essai')}")
    print(f"Validées à la fin de la boucle : {pct('valides_final')}")
    print(f"Tours moyens par clause        : {s['tours_moyens']}  ({s['essais_total']} rédactions au total)")
    print("\nMotifs de rejet (sur toutes les rédactions) :")
    for k, v in s["motifs_rejet"].items():
        print(f"   {v:4d}  {k}")
    if not s["motifs_rejet"]:
        print("   aucun")

    print("\n=== Rédacteur : qualité mesurable automatiquement ===")
    print(f"Score des règles de déséquilibre : {s['score_regles_avant_moyen']} avant -> {s['score_regles_apres_moyen']} après "
          f"(réduit pour {s['desequilibre_reduit']} / {n})")
    print(f"Suggestions avec espaces réservés ([AMOUNT]...) : {pct('avec_espaces_reserves')}")
    print(f"Ressemblance moyenne avec l'original : {s['ressemblance_moyenne']:.2f}  (0 = tout réécrit, 1 = inchangé)")
    print(f"Repli sur un modèle fixe (LLM sans réponse ou mode sans LLM) : {s['repli_modele_fixe']} / {n}")
    print(f"Laissées telles quelles (jugées déjà équilibrées) : {s['laissees_telles_quelles']} / {n}")

    print("\nPar catégorie (validées à la fin / clauses) :")
    per = defaultdict(lambda: [0, 0])
    for r in rows:
        per[r["categorie"]][1] += 1
        per[r["categorie"]][0] += r["verdict_final"] == "ok"
    for cat, (ok, tot) in per.items():
        print(f"   {cat:30s} {ok:2d} / {tot}")


def write_csv(rows: list[dict], path: Path):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["id", "categorie", "originale", "proposee", "verdict_verificateur", "problemes_restants", *HUMAN_COLS])
        for r in rows:
            proposee = "[INCHANGÉE : jugée déjà équilibrée] " + r["proposee"] if r.get("sans_changement") else r["proposee"]
            w.writerow([r["id"], r["categorie"], r["originale"], proposee, r["verdict_final"],
                        " | ".join(r["historique"][-1]["problemes"]), "", "", "", ""])


# ---------------------------------------------------------------- notation humaine

def score_human(path: Path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        sample = f.read(4096)
        f.seek(0)
        delim = ";" if sample.count(";") >= sample.count(",") else ","
        rows = list(csv.DictReader(f, delimiter=delim))
    graded = [r for r in rows if all(str(r.get(c, "")).strip() in ("0", "1") for c in HUMAN_COLS[:3])]
    if not graded:
        sys.exit("Aucune ligne notée : remplis les colonnes objet_conserve, plus_equilibree et "
                 "redaction_correcte avec 0 ou 1.")
    n = len(graded)
    print(f"{n} clauses notées sur {len(rows)}\n")
    for c in HUMAN_COLS[:3]:
        k = sum(r[c].strip() == "1" for r in graded)
        print(f"{c:22s} : {k:3d} / {n}  ({100 * k / n:.0f} %)")
    good = [all(r[c].strip() == "1" for c in HUMAN_COLS[:3]) for r in graded]
    ok = [r["verdict_verificateur"].strip() == "ok" for r in graded]
    print(f"\nBONNES suggestions (les 3 critères à 1) : {sum(good)} / {n}  ({100 * sum(good) / n:.0f} %)")

    tp = sum(g and o for g, o in zip(good, ok))           # bonne, acceptée
    tn = sum(not g and not o for g, o in zip(good, ok))   # mauvaise, rejetée
    strict = sum(g and not o for g, o in zip(good, ok))   # bonne, rejetée
    lax = sum(not g and o for g, o in zip(good, ok))      # mauvaise, acceptée
    print("\n=== Le Vérificateur est-il d'accord avec toi ? ===")
    print(f"{'':28s} {'tu dis bonne':>13s} {'tu dis mauvaise':>16s}")
    print(f"{'Vérificateur : ok':28s} {tp:13d} {lax:16d}")
    print(f"{'Vérificateur : à corriger':28s} {strict:13d} {tn:16d}")
    print(f"\nAccord : {tp + tn} / {n}  ({100 * (tp + tn) / n:.0f} %)")
    print(f"Trop strict (rejette une bonne suggestion)   : {strict}")
    print(f"Trop laxiste (accepte une mauvaise suggestion) : {lax}")
    if tp + lax:
        print(f"Quand il dit « ok », il a raison dans {100 * tp / (tp + lax):.0f} % des cas")


# ---------------------------------------------------------------- programme

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sans-llm", action="store_true", help="baseline : modèles de clauses fixes, sans LLM")
    ap.add_argument("--suffixe", default="", help="ajouté au nom des fichiers (ex. v2) pour ne pas écraser un run précédent")
    ap.add_argument("--noter", type=Path, help="CSV noté à la main -> calcule l'accord avec le Vérificateur")
    args = ap.parse_args()

    if args.noter:
        score_human(args.noter)
        return
    if args.sans_llm:
        os.environ["LLM_BACKEND"] = "none"     # avant l'import de config

    from projet44 import config
    from projet44.llm import llm_enabled
    tag = (config.OLLAMA_MODEL if llm_enabled() else "sans-llm").replace(":", "_")
    if args.suffixe:
        tag += "_" + args.suffixe
    clauses = select_clauses(args.n, args.seed)
    print(f"Modèle : {tag} | {len(clauses)} clauses risquées de test | "
          f"au plus {config.MAX_CRITIQUE_ITERATIONS} tours Rédacteur -> Vérificateur")
    print("Catégories : " + ", ".join(f"{c} ({k})" for c, k in Counter(g["category"] for g in clauses).items()))

    out_dir = config.OUTPUT_DIR / "predictions"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"redacteur_{tag}_n{len(clauses)}.json"
    rows, t0 = [], time.time()
    for i, g in enumerate(clauses, 1):
        t1 = time.time()
        r = run_one(i, g)
        rows.append(r)
        print(f"[{i:2d}/{len(clauses)}] {g['category'][:28]:28s} risque {r['niveau_risque']:6s} | "
              f"{r['tours']} tour(s) -> {r['verdict_final']:10s} | règles {r['score_regles_avant']} -> "
              f"{r['score_regles_apres']} | {time.time() - t1:.0f} s", flush=True)
        out_json.write_text(json.dumps({"meta": {"modele": tag, "n": len(clauses), "seed": args.seed},
                                        "clauses": rows}, ensure_ascii=False, indent=1), encoding="utf-8")

    summary = summarize(rows)
    summary["duree_s"] = round(time.time() - t0)
    print_summary(summary, rows)
    out_json.write_text(json.dumps({"meta": {"modele": tag, "n": len(clauses), "seed": args.seed},
                                    "resume": summary, "clauses": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    out_csv = out_dir / f"redacteur_{tag}_n{len(clauses)}_a_noter.csv"
    write_csv(rows, out_csv)
    print(f"\nDurée : {summary['duree_s'] / 60:.1f} min")
    print(f"Résultats : {out_json}")
    print(f"À noter à la main : {out_csv}")


if __name__ == "__main__":
    main()
