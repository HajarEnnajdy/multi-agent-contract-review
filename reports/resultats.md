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

## Observations

- Le LLM triple la précision (0,24 → 0,71) mais le rappel reste bas (~0,21).
- Le 3b fait aussi bien que le 7b pour l'extraction, et 3 fois plus vite.
- Vitesse : mini-contrat en ~30 min sur PC (3b, CPU) contre 112 s sur Colab (7b, GPU).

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
