# Résultats des modèles de reconnaissance (20/12/2026)

Entrée commune : landmarks MediaPipe Holistic (mains, 13 points du haut du corps, 19 points du visage),
300 valeurs par image, 64 images au maximum. Signeurs de validation et de test jamais vus à l'entraînement.
Choix du modèle : **macro-F1 de validation uniquement** ; le test ne sert qu'au rapport.

## Run 1 — Kaggle GPU T4, 40 époques, 259 classes (250 GISLR + 9 médicales)

| Architecture | F1 val | Top-5 val | F1 test | Top-5 test | F1 test quotidien | F1 test médical (n=71) |
|---|---|---|---|---|---|---|
| GRU bidirectionnel | 0,571 | 0,756 | 0,666 | 0,869 | 0,661 | 0,836 |
| LSTM bidirectionnel | 0,551 | 0,750 | 0,651 | 0,859 | 0,645 | 0,843 |
| **TCN (modèle actif)** | **0,581** | 0,770 | 0,678 | 0,875 | 0,670 | 0,926 |
| Transformer | 0,577 | 0,760 | 0,679 | 0,870 | 0,674 | 0,852 |

## Run 2 — entraînement long (jusqu'à 120 époques, patience 20)

| Architecture | Époques (meilleure) | F1 val | Top-5 val | F1 test | Top-5 test | F1 test médical |
|---|---|---|---|---|---|---|
| TCN long | 107 (87) | 0,587 | 0,765 | 0,665 | 0,860 | 0,874 |
| Transformer long | 120 (105) | 0,576 | 0,745 | 0,679 | 0,854 | 0,882 |

**Décision : le TCN du run 1 reste le modèle actif.** Le TCN long ne gagne que +0,006 de F1 de validation
(top-5 de validation plus bas), un écart inférieur à la variabilité entre signeurs (3 signeurs en validation,
classement inversé sur les 3 signeurs de test). Les courbes plafonnent vers 0,58 en validation dès ~60 époques :
la limite vient de la diversité des données, pas de la durée d'entraînement.
Le modèle long est conservé dans `models/kaggle_long/` (hors dépôt).

## Modèle local provisoire — CPU, 24 classes (14 quotidiennes + 10 médicales)

GRU retenu (F1 val 0,834) ; F1 test 0,826, médical 0,876. Utilisé seulement si le modèle Kaggle est absent.

## Test de bout en bout (caméra simulée)

20 vidéos médicales du split de test rejouées image par image via `/ws/stream` (`scripts/e2e_stream_test.py`) :

| Modèle | Top-1 | Top-5 |
|---|---|---|
| Local (24 classes) | 17/20 | 19/20 |
| **Kaggle TCN (259 classes)** | **18/20** | 19/20 (20/20 en mode enregistrement) |

Limite : ce test ne couvre que le vocabulaire médical (GISLR ne fournit pas de vidéos).

## Référence antérieure

BiGRU médical (anciens landmarks Pose + Hand, 10 classes) : F1 test 0,60–0,65 sur les mêmes 71 vidéos.

## Épellation (fingerspelling) — run Kaggle `asl-med-fingerspell` (20/12/2026)

- Données : compétition Kaggle *Google – ASL Fingerspelling Recognition* (train + supplemental),
  landmarks MediaPipe Holistic ; phrases épelées réelles (adresses, numéros, URL, noms), 59 caractères.
- Split **par signeur** : 92 892 séquences d'entraînement, 3 690 validation, 3 520 test (signeurs non vus).
- Modèle : convolutions + attention, perte CTC, 7,0 M paramètres ; 46 époques (4,3 h sur GPU),
  meilleure époque 39 (choisie sur la validation).
- Entrée : main dominante (miroir si gaucher), autre main, 7 points de pose ; frames sans main retirées.

| Jeu | Score Levenshtein normalisé (N−D)/N | CER |
|---|---|---|
| Validation (glouton) | 0,625 | 0,375 |
| **Test (glouton)** | **0,724** | **0,276** |
| Test, faisceau (896 premières séquences) | 0,717 | 0,283 |

L'écart validation/test vient de la variabilité entre signeurs (peu de signeurs par split).
Exemples test : « 676-890-7607 » → « 676-890-7607 » ; « www.horseillustrated.com/ » →
« www.horseilustrated.com/ » ; « 1786 south faust road » → « 9 faustro oad ».
Usage dans l'application : le mode « Épeler » renvoie les 3 meilleures lectures ; avec l'IA Claude,
elles sont départagées par le contexte (sans jamais inventer de lettres hors des candidats).
Fichiers : `models/fingerspell/` (hors dépôt), journaux dans `outputs/kaggle_runs/fingerspell/`.
