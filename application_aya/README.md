# ASL Medical Translator

## Plan du projet : où trouver quoi

| Dossier | Contenu |
|---|---|
| `webapp/` | **L'interface** (application web). `server.py` = serveur ; `static/` = pages et écrans (`index.html`, `app.js`, `style.css`, `i18n.js` pour FR/EN/AR, `avatar*.js` pour l'avatar 3D). |
| `src/asl_med/` | **Le code de l'application** utilisé par l'interface : reconnaissance des signes (`recognizer.py`, `holistic.py`), épellation (`fingerspell*.py`), texte → signes (`text_to_signs.py`, `gloss_english.py`), vocabulaire (`vocab.py`), comptes médecins et patients (`clinic.py`), Claude (`llm_translate.py`). |
| `models/` | **Les modèles entraînés**. `kaggle/` = modèle utilisé par l'appli (TCN, 259 signes) ; `kaggle_long/` = essai d'entraînement long ; `local/` = modèle de secours CPU ; `fingerspell/` = modèle d'épellation. Chaque dossier contient sa fiche (`model_card.json`). |
| `kaggle/` | **L'entraînement** sur GPU Kaggle : scripts (`asl_train.py`, `fs_train.py`), notebooks et `README_KAGGLE.md`. |
| `kaggle_upload/` | Données préparées pour l'envoi sur Kaggle. |
| `assets/` | Bibliothèque de signes enregistrés rejoués par l'avatar (`sign_library/`) et sources de l'avatar. |
| `data/` | Les jeux de données (vidéos et landmarks). Non envoyés sur GitHub. |
| `outputs/` | Résultats produits : évaluations, tests de bout en bout, comptes et consultations (`clinic/`). Non envoyés sur GitHub. |
| `scripts/` | Outils de l'appli actuelle : extraction des vidéos médicales, construction de la bibliothèque de signes, conversion de l'avatar, tests (`test_clinic.py`, `e2e_stream_test.py`). |
| `tests/` | Tests unitaires. |
| `docs/` | Audit, résultats des modèles (`RESULTATS_MODELES.md`) et rapports JSON. |
| `ancien_pipeline/` | Les premières versions, conservées : `landmarks/` (extraction, normalisation, diagnostics des mains), `entrainement/` (BiGRU, vocabulaire quotidien), `app_streamlit/` (ancienne appli). L'appli web n'en dépend pas. |
| À la racine | `run_app.ps1` (lancer l'appli), `Dockerfile.webapp` + `LISEZ-MOI-DOCKER.md` (image Docker pour la prof), `Dockerfile` + `docker-compose.yml` (ancien conteneur), `requirements*.txt` et `pyproject.toml` (dépendances). |

> **Mise à jour du 19/12/2026 : application intégrée.** Audit complet et plan : `docs/AUDIT_2026-12-19.md`.
>
> | Besoin | Commande / fichier |
> |---|---|
> | Lancer l'application locale | `powershell -ExecutionPolicy Bypass -File run_app.ps1`, puis ouvrir http://127.0.0.1:8000 (Chrome ou Edge) |
> | Entraîner sur Kaggle GPU | `kaggle/README_KAGGLE.md` (notebook `kaggle/notebook/asl-med-train.ipynb`) |
> | Ré-extraire les vidéos médicales (Holistic) | `D:\conda_envs\asl-med\python.exe scripts\extract_holistic_medical.py` (reprise automatique) |
> | Bibliothèque de signes de l'avatar | `D:\conda_envs\asl-med\python.exe scripts\build_sign_library.py` |
> | Tests | `D:\conda_envs\asl-med\python.exe -m unittest tests.test_holistic_parity tests.test_gloss_english` |
>
> Modèle chargé par l'application : `models/kaggle/asl_model.pt` (export Kaggle), sinon `models/local/asl_model.pt` (modèle provisoire CPU).
> Avatar humain 3D : déposer un modèle VRM sous licence compatible dans `webapp/static/vendor/avatar.vrm`.
> L'ancienne application Streamlit est conservée telle quelle dans `ancien_pipeline/app_streamlit/app.py` (à lancer depuis la racine : `streamlit run ancien_pipeline/app_streamlit/app.py`).

Système de traduction bidirectionnelle en langue des signes américaine (ASL) pour le domaine médical, préparé dans un environnement **Docker CPU-only (Linux AMD64, Python 3.11)** partageable entre binômes.

---

## 1. Prérequis

- Système hôte **Windows 10/11 (64 bits)**, Linux ou macOS avec architecture x86_64/AMD64 (ou émulation Docker).
- **Docker Desktop** installé et démarré (avec Docker Engine et Docker Compose v2, `docker compose`).
- Aucun GPU CUDA requis (configuration 100 % CPU).
- Au moins ~8 Go d'espace disque libre pour l'image Docker Python + dépendances ML (`torch` CPU, `mediapipe`, `opencv-contrib-python`, etc.), en plus du dossier de travail contenant les données.

---

## 2. Installation de Docker Desktop (Windows)

1. Télécharger et installer **Docker Desktop for Windows** depuis le site officiel Docker (backend **WSL 2** recommandé).
2. Activer la virtualisation matérielle et WSL 2 si demandé lors de l'installation.
3. Lancer Docker Desktop et vérifier dans un terminal PowerShell que Docker répond :
   ```powershell
   docker --version
   docker compose version
   ```

---

## 3. Architecture des dossiers et données

Les données volumineuses ne sont **pas copiées dans l'image Docker** (`.dockerignore` exclut `data/` et `outputs/`). Elles sont montées depuis votre workspace via des volumes Docker :

| Rôle | Chemin Windows (hôte) | Chemin Linux (conteneur) | Variable d'environnement |
| --- | --- | --- | --- |
| Racine projet | `<workspace>/` | `/app` | `ASL_PROJECT_ROOT=/app` |
| Dataset original (552 vidéos, annotations, modèle `.task`) | `<workspace>/data/dataset_Aya_ASL/` | `/app/data/dataset_Aya_ASL` | `ASL_DATASET_ROOT=/app/data/dataset_Aya_ASL` |
| Sorties et résultats (549 NPZ stabilisés, baseline RGB, rapports) | `<workspace>/outputs/` | `/app/outputs` | `ASL_OUTPUT_ROOT=/app/outputs` |

Contenu clé déjà préparé dans `outputs/` :
- `outputs/landmarks_full/stabilized/` : **549 fichiers `.npz` stabilisés** (`train`, `validation`, `test`), avec `processing_manifest.csv` et `processing_summary.json`.
- `outputs/experiments/video_baseline/` : checkpoint `best_model.pt` et résultats du baseline RGB.

Les fichiers modifiés sous Windows ou dans le conteneur sont immédiatement partagés entre les deux environnements.

---

## 4. Commandes Docker principales

Toutes les commandes s'exécutent à la racine du projet (`ASL Medical Translator/`).

### Construire l'image Docker
```powershell
docker compose build
```

### Démarrer le conteneur en arrière-plan
```powershell
docker compose up -d
```

### Ouvrir un terminal interactif dans le conteneur
```powershell
docker compose exec asl-med bash
```

### Arrêter et supprimer le conteneur (les données restent sur le disque hôte)
```powershell
docker compose down
```

---

## 5. Exécuter les tests dans le conteneur

Une fois le conteneur démarré (`docker compose up -d`), lancer les tests unitaires sans relancer le pipeline complet :

```powershell
docker compose exec asl-med bash -c "python -m unittest tests.test_paths -v && python -m unittest discover -s ancien_pipeline/landmarks -p test_full_landmark_pipeline.py -v"
```

Ou directement depuis le shell interactif du conteneur (`docker compose exec asl-med bash`) :

```bash
python -m unittest tests.test_paths -v && python -m unittest discover -s ancien_pipeline/landmarks -p test_full_landmark_pipeline.py -v
```

Vérifier les ressources de la Phase 6 (`asl_med.paths`) :

```bash
python -c "import json; from asl_med.paths import validate_phase6_resources; print(json.dumps(validate_phase6_resources(), indent=2))"
```

---

## 6. Partager le projet avec votre binôme

Pour permettre une reprise exacte sur un autre poste :

1. **Compresser / transférer le dossier complet du projet** (`ASL Medical Translator/`), en veillant à inclure :
   - Le code et la configuration (`src/`, `tests/`, `ancien_pipeline/`, `Dockerfile`, `docker-compose.yml`, `pyproject.toml`, `requirements.docker.txt`, `requirements.txt`, `docs/`).
   - Le dataset (`data/dataset_Aya_ASL/`).
   - Les sorties précalculées (`outputs/landmarks_full/` et `outputs/experiments/video_baseline/`).
   - Vous pouvez omettre les dossiers `__pycache__/` pour alléger l'archive.
   - *(Note : si vous utilisez Git avec `.gitignore`, les vidéos, `.npz` et checkpoints volumineux sont ignorés et doivent être transférés séparément dans `data/dataset_Aya_ASL/` et `outputs/`.)*
2. Sur le poste du binôme, ouvrir un terminal à la racine du dossier reçu, puis exécuter :
   ```powershell
   docker compose build
   docker compose up -d
   docker compose exec asl-med bash -c "python -m unittest tests.test_paths -v && python -m unittest discover -s ancien_pipeline/landmarks -p test_full_landmark_pipeline.py -v"
   ```

---

## 7. Limites connues

- **Webcam et affichage graphique (`cv2.imshow`) sous Windows** : Docker Desktop sous Windows n'expose pas directement la webcam Windows (DirectShow / `CAP_DSHOW`) ni un serveur X11/GUI par défaut dans le conteneur Linux. Le script temporaire `test_webcam_mediapipe.py` doit donc être exécuté localement sous Windows plutôt que dans Docker.
- **CPU uniquement** : l'image utilise PyTorch CPU (`torch==2.15.0+cpu`), sans accélération GPU CUDA.
- **Scripts historiques du dataset** : les scripts d'origine présents dans `data/dataset_Aya_ASL/scripts/` (ex. `train_video_baseline.py`, `preprocess_videos.py`, `build_dataset_aya_asl.py`) sont conservés à titre d'archive et n'ont pas été refactorisés pour `asl_med.paths`.
- **Dépendances des phases ultérieures** : les paquets API/UI/ASR (`starlette`, `uvicorn`, `websockets`, `streamlit`) sont répertoriés comme groupe optionnel `[project.optional-dependencies].future-ui-api` dans `pyproject.toml` et ne sont pas installés dans le socle Phase 5/6 actuel.
