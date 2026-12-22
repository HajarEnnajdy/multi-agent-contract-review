# Résultats des expériences

## Extracteur (CUAD, 15 catégories à risque)

| Date | Configuration | Modèle | Contrats | P | R | F1 | Temps / contrat |
|---|---|---|---|---|---|---|---|
| 08/12 | Baseline mots-clés | aucun | 102 | 0,23 | 0,28 | 0,25 | < 1 s |
| 09/12 | Baseline mots-clés | aucun | 10 | 0,24 | 0,25 | 0,24 | < 1 s |
| 09/12 | LLM prompt v1 | qwen2.5:3b | 10 | 0,62 | 0,22 | 0,33 | 14 s |
| 09/12 | LLM prompt v1 | qwen2.5:7b | 10 | 0,71 | 0,21 | 0,32 | 47 s |
| 10/12 | Baseline mots-clés v2 | aucun | 10 | 0,21 | 0,47 | 0,29 | < 1 s |
| 10/12 | LLM prompt v2 + pré-filtre v2 | qwen2.5:7b | 10 | 0,59 | 0,34 | 0,43 | 39 s |
| 10/12 | LLM prompt v3 (officielles + few-shot) | qwen2.5:7b | 10 | 0,58 | 0,30 | 0,40 | 35 s |
| 10/12 | LLM prompt v2 + pré-filtre v2 | qwen2.5:7b | 30 | 0,56 | 0,35 | 0,43 | 40 s |
| 10/12 | LLM prompt v3 + pré-filtre v2 | qwen2.5:7b | 30 | 0,65 | 0,30 | 0,41 | 34 s |
| 11/12 | LLM prompt v2 + pré-filtre hybride | qwen2.5:7b | 10 | 0,49 | 0,36 | 0,42 | 44 s |
| 11/12 | LLM prompt v2 + pré-filtre hybride | qwen2.5:14b | 10 | 0,54 | 0,57 | 0,55 | ~100 s |

Matériel : baseline sur PC (CPU) ; LLM sur Google Colab (GPU T4).
## Trois métriques — baseline sans LLM (102 contrats de test, 15 catégories)

| Configuration | Par passage (P / R / F1) | Par contrat (P / R / F1) | Localisation |
|---|---|---|---|
| Mots-clés v2, sans LLM | 0,18 / 0,46 / 0,26 | 0,56 / 0,94 / 0,71 | 75 % | 

## Observations

- Le LLM triple la précision (0,24 → 0,71) mais le rappel reste bas (~0,21).
- Le 3b fait aussi bien que le 7b pour l'extraction, et 3 fois plus vite.
- Vitesse : mini-contrat en ~30 min sur PC (3b, CPU) contre 112 s sur Colab (7b, GPU).
- Une fois le pré-filtre amélioré, le LLM devient la limite : le 14b extrait 135 citations contre 95 pour le 7b, et le F1 passe de 0,42 à 0,55. Seulement 5 à 7 % des citations sont rejetées par la vérification.


## Analyse d'erreurs

- Rédacteur (3b, PC) : 0 suggestion validée sur 3 (reformulation vide ; clause annoncée mais jamais écrite ; mauvaise partie favorisée).
- Rédacteur (7b, Colab) : 1 suggestion validée sur 3.

## Idées d'amélioration

- Dédoublonner le clausier, ou ne garder qu'une référence par contrat d'origine.
- Vérificateur plus strict : rejeter une proposition qui contient « Category: », « Rationale: » ou qui se termine par « : ».
- Prompt du Rédacteur : ajouter un exemple de bonne reformulation (few-shot).

## Diagnostic du rappel
| v3 (hybride : mots-clés + classifieur appris, seuil 0,2) | 66 % (93 % avec doublons) | 59 | 19,5 |
- Le classifieur est entraîné uniquement sur les contrats d'entraînement et son seuil est choisi sur une validation : pas de fuite vers le test.

- Le diagnostic montre que, une fois le pré-filtre amélioré, la perte principale vient de la capacité du LLM (7B paramètres) à extraire toutes les clauses d'une section. »

## Détecteur-Déséquilibres — UNFAIR-ToS (LexGLUE), jeu de test

| Configuration | Échantillon | Micro-F1 | Macro-F1 | Abusive ? P / R / F1 |
|---|---|---|---|---|
| Règles seules | complet (1 607 phrases) | 0,40 | 0,46 | 0,31 / 0,75 / 0,44 |
| Règles seules | équilibré (344 phrases) | 0,69 | 0,70 | 0,79 / 0,75 / 0,77 |

Observation : les règles détectent le sujet (ex. arbitrage : 6 vrais positifs pour 126 faux) mais pas le caractère abusif.

| LLM qwen2.5:14b | complet (1 607 phrases) | 0,49 | 0,55 | 0,36 / 0,95 / 0,52 |

Observation : sur le jeu complet, le LLM détecte 95 % des clauses abusives mais signale 294 phrases équitables
sur ~1 435 (précision 0,36). L'échantillon équilibré surestimait la précision (0,83).
## Comparateur — recherche RAG (613 clauses de test CUAD, 15 catégories, CPU, 188 s)

Sans filtre de catégorie (micro) :
| Méthode | Hit@1 | P@3 | Hit@3 | MRR |
|---|---|---|---|---|
| Hasard | 0.08 | 0.08 | 0.21 | - |
| TF-IDF | 0.74 | 0.71 | 0.87 | 0.81 |
| Embeddings MiniLM | 0.73 | 0.69 | 0.86 | 0.80 |
Macro Hit@1 : embeddings 0.69 / TF-IDF 0.67.

Avec filtre : score moyen de la meilleure référence 0.69 ; AUC bonne vs autre catégorie = 0.94.
Limite : sans LLM, deviation > 0.6 pour seulement 7/613 clauses -> seuil du Détecteur à recalibrer (~0.45).

## Rédacteur + Vérificateur : notation humaine (qwen2.5:14b, 30 clauses)

Notation pré-remplie automatiquement, puis vérifiée et corrigée par l'auteure (X corrections sur 90).

| Critère | Résultat |
|---|---|
| Objet conservé | 27 / 30 (90 %) |
| Plus équilibrée | 13 / 30 (43 %) |
| Rédaction correcte | 15 / 30 (50 %) |
| **Bonnes suggestions (3 critères)** | **7 / 30 (23 %)** |

Vérificateur vs notation humaine : accord 22 / 30 (73 %) ; trop strict 6 ; trop laxiste 2 ; quand il dit « ok », il a raison 1 fois sur 3.

Constats : (1) le juge LLM rejette les clauses rendues réciproques ; (2) le Rédacteur invente des chiffres ou des clauses et fait de la fausse réciprocité ; (3) environ 8 clauses étaient déjà réciproques (les règles détectent le sujet, pas le déséquilibre).

## Rédacteur + Vérificateur : itérations v1 -> v2 -> v3 (qwen2.5:14b, mêmes 30 clauses)

Notation pré-remplie automatiquement, puis vérifiée et corrigée par l'auteure.

| | v1 | v2 | v3 |
|---|---|---|---|
| Bonnes suggestions (3 critères) | 7/30 (23 %) | 13/30 (43 %) | 21/30 (70 %) |
| Plus équilibrée | 43 % | 43 % | 73 % |
| Rédaction correcte | 50 % | 60 % | 73 % |
| Accord Vérificateur / humain | 73 % | 50 % | 73 % |
| Trop strict / trop laxiste | 6 / 2 | 1 / 14 | 8 / 0 |
| Précision du « ok » | 33 % | 46 % | 100 % |
| Durée | 40 min | 25 min | 36 min |

v3 : 8 clauses déjà réciproques détectées automatiquement (sans LLM) ; hors de ces 8, 13/22 réécritures bonnes (59 %).
Baseline sans LLM v3 : 9/30 bonnes ; accord Vérificateur / humain 97 % (contrôles déterministes fiables).
Limite : le juge LLM (14b) est difficile à calibrer ; en v3 il est trop strict (fausse réciprocité signalée sur des résiliations rendues réciproques), défaut jugé acceptable car la validation humaine suit.

## Détecteur v2 : classifieur appris sur UNFAIR-ToS (test complet, 1 607 phrases)

TF-IDF (mots + caractères) + régression logistique, un classifieur par type ; entraîné sur train (5 532 phrases), seuils réglés sur validation (2 275), évalué une seule fois sur test. 15 s sur CPU.

| Méthode | micro-F1 | macro-F1 | Abusive ? P / R / F1 |
|---|---|---|---|
| Règles seules | 0.40 | 0.46 | 0.31 / 0.75 / 0.44 |
| LLM qwen2.5:14b seul | 0.49 | 0.55 | 0.36 / 0.95 / 0.52 |
| Classifieur appris | 0.75 | 0.77 | 0.82 / 0.80 / 0.81 |
| Référence LexGLUE (fine-tuning) | - | 0.80 | - |

Précision x2,3 au prix de 15 points de rappel.