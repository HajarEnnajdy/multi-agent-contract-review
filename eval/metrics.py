"""Métriques de l'Extracteur, calculées à partir de prédictions enregistrées (aucun appel au LLM).

Trois métriques complémentaires :

1. PAR PASSAGE (la plus sévère) : chaque passage annoté par les juristes doit être retrouvé.
   Une prédiction est juste si elle chevauche une annotation de la même catégorie.
   -> mesure l'EXHAUSTIVITÉ de l'extraction.

2. PAR CONTRAT (présence) : pour chaque contrat et chaque catégorie, la question est
   « la catégorie est-elle présente dans ce contrat ? ». Il suffit de trouver UN passage.
   -> mesure l'UTILITÉ pour l'utilisateur (« ce contrat a-t-il une clause de ce type ? »).
   Vrai positif : catégorie annotée ET au moins une prédiction ; faux positif : prédiction sans
   annotation ; faux négatif : annotation sans aucune prédiction.

3. LOCALISATION : parmi les vrais positifs « par contrat », part des cas où les passages prédits
   couvrent au moins 50 % d'un passage annoté (la citation montre-t-elle le bon endroit ?).
"""
from collections import defaultdict


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def _overlap(a0, a1, b0, b1) -> int:
    return max(0, min(a1, b1) - max(a0, b0))


def compute(predictions: dict, gold: dict, categories: list[str]) -> dict:
    """predictions : {contrat: [{"category", "start", "end"}, ...]} pour CHAQUE contrat évalué
    gold        : {contrat: [{"category", "start", "text"}, ...]}
    Renvoie {"passage": {cat: (tp, fp, fn)}, "contrat": {...}, "localisation": {cat: (ok, total)}}."""
    cats = set(categories)
    passage = {c: [0, 0, 0] for c in categories}
    contrat = {c: [0, 0, 0] for c in categories}
    loc = {c: [0, 0] for c in categories}

    for cid, preds in predictions.items():
        preds = [p for p in preds if p["category"] in cats]
        golds = [g for g in gold.get(cid, []) if g["category"] in cats]

        # 1. par passage
        matched = set()
        for p in preds:
            hit = [i for i, g in enumerate(golds) if g["category"] == p["category"]
                   and _overlap(p["start"], p["end"], g["start"], g["start"] + len(g["text"])) > 0]
            if hit:
                passage[p["category"]][0] += 1; matched.update(hit)
            else:
                passage[p["category"]][1] += 1
        for i, g in enumerate(golds):
            if i not in matched:
                passage[g["category"]][2] += 1

        # 2. par contrat + 3. localisation
        by_cat_p, by_cat_g = defaultdict(list), defaultdict(list)
        for p in preds:
            by_cat_p[p["category"]].append((p["start"], p["end"]))
        for g in golds:
            by_cat_g[g["category"]].append((g["start"], g["start"] + len(g["text"])))
        for c in categories:
            has_p, has_g = bool(by_cat_p[c]), bool(by_cat_g[c])
            if has_p and has_g:
                contrat[c][0] += 1
                best = max(_overlap(ps, pe, gs, ge) / max(1, ge - gs)
                           for gs, ge in by_cat_g[c] for ps, pe in by_cat_p[c])
                loc[c][1] += 1
                loc[c][0] += int(best >= 0.5)
            elif has_p:
                contrat[c][1] += 1
            elif has_g:
                contrat[c][2] += 1
    return {"passage": passage, "contrat": contrat, "localisation": loc}


def report(res: dict, categories: list[str], title: str = "") -> str:
    """Tableau lisible des trois métriques, par catégorie et au global (micro)."""
    lines = []
    if title:
        lines.append(title)
    lines.append(f"{'Catégorie':32s} | {'PAR PASSAGE':^25s} | {'PAR CONTRAT':^25s} | Localis.")
    lines.append(f"{'':32s} |  P    R    F1  (TP/FP/FN) |  P    R    F1  (TP/FP/FN) |  >=50%")
    lines.append("-" * 104)
    tot = {"passage": [0, 0, 0], "contrat": [0, 0, 0], "loc": [0, 0]}
    for c in categories:
        a, b, l = res["passage"][c], res["contrat"][c], res["localisation"][c]
        for k, v in (("passage", a), ("contrat", b)):
            for i in range(3):
                tot[k][i] += v[i]
        tot["loc"][0] += l[0]; tot["loc"][1] += l[1]
        if sum(a) + sum(b) == 0:
            continue
        pa, pb = prf(*a), prf(*b)
        ls = f"{l[0] / l[1]:5.0%}" if l[1] else "   - "
        lines.append(f"{c:32s} | {pa[0]:.2f} {pa[1]:.2f} {pa[2]:.2f} ({a[0]}/{a[1]}/{a[2]})".ljust(61)
                     + f"| {pb[0]:.2f} {pb[1]:.2f} {pb[2]:.2f} ({b[0]}/{b[1]}/{b[2]})".ljust(28) + f"| {ls}")
    lines.append("-" * 104)
    pa, pb = prf(*tot["passage"]), prf(*tot["contrat"])
    ls = f"{tot['loc'][0] / tot['loc'][1]:5.0%}" if tot["loc"][1] else "   - "
    lines.append(f"{'MICRO (global)':32s} | {pa[0]:.2f} {pa[1]:.2f} {pa[2]:.2f}".ljust(61)
                 + f"| {pb[0]:.2f} {pb[1]:.2f} {pb[2]:.2f}".ljust(28) + f"| {ls}")
    return "\n".join(lines)
