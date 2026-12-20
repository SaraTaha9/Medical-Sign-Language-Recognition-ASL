# Application web d'Aya : ASL Medical Translator

Ce dossier contient l'application complète et fonctionnelle : l'interface web, le code, les modèles entraînés et la bibliothèque de signes de l'avatar. Il est indépendant du reste du dépôt : il a son propre `src/asl_med`, qui n'est pas celui de la racine.

## Lancer l'application

Depuis ce dossier, avec Python 3.11 :

```
pip install -r requirements.txt
python -m uvicorn webapp.server:app --host 127.0.0.1 --port 8000
```

Ouvrir ensuite http://127.0.0.1:8000 dans Chrome ou Edge. Créer un compte médecin, puis un patient, et ouvrir une consultation.

Sous Windows, `run_app.ps1` fait la même chose, mais il utilise le chemin Python de l'ordinateur d'Aya (`D:\conda_envs\asl-med`) : adaptez-le.

## Ce qu'il y a dedans

| Dossier | Contenu |
|---|---|
| `webapp/` | L'interface : serveur Starlette, pages, avatar 3D, traductions FR/EN/AR |
| `src/asl_med/` | Reconnaissance, épellation, texte → signes, comptes médecins et patients |
| `models/` | `kaggle/` = modèle actif (TCN, 259 signes) ; `fingerspell/` = épellation ; `local/` = modèle de secours |
| `assets/sign_library/` | Signes enregistrés rejoués par l'avatar |
| `kaggle/` | Entraînement sur GPU Kaggle |
| `scripts/`, `tests/`, `docs/` | Outils, tests, résultats des modèles |

Le plan détaillé, les résultats et les commandes sont dans `README.md` et `docs/RESULTATS_MODELES.md`.

## Données

Les comptes, les patients et les consultations sont écrits dans `outputs/` (ou dans le dossier donné par la variable `ASL_DATA_DIR`). `outputs/` est ignoré par Git : **aucune donnée patient n'est dans le dépôt**, et il ne faut pas en ajouter.

L'option Claude (reformulation par IA) ne marche qu'avec une clé API Anthropic personnelle, dans la variable `ANTHROPIC_API_KEY`. Ne la mettez jamais dans le dépôt.

## Vérifié avant l'envoi

Lancée depuis ce dossier, l'application charge le modèle de 259 signes et sert la page. La création d'un compte et d'un patient, la traduction anglais → signes et l'animation de l'avatar fonctionnent.
