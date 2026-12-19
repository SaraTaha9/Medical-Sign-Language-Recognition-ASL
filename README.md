# ASL Medical Translator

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
docker compose exec asl-med python -m unittest tests.test_paths test_full_landmark_pipeline -v
```

Ou directement depuis le shell interactif du conteneur (`docker compose exec asl-med bash`) :

```bash
python -m unittest tests.test_paths test_full_landmark_pipeline -v
```

Vérifier les ressources de la Phase 6 (`asl_med.paths`) :

```bash
python -c "import json; from asl_med.paths import validate_phase6_resources; print(json.dumps(validate_phase6_resources(), indent=2))"
```

---

## 6. Partager le projet avec votre binôme

Pour permettre une reprise exacte sur un autre poste :

1. **Compresser / transférer le dossier complet du projet** (`ASL Medical Translator/`), en veillant à inclure :
   - Le code et la configuration (`src/`, `tests/`, scripts Python à la racine, `Dockerfile`, `docker-compose.yml`, `pyproject.toml`, `requirements.docker.txt`, `requirements.txt`, `docs/`).
   - Le dataset (`data/dataset_Aya_ASL/`).
   - Les sorties précalculées (`outputs/landmarks_full/` et `outputs/experiments/video_baseline/`).
   - Vous pouvez omettre les dossiers `__pycache__/` pour alléger l'archive.
   - *(Note : si vous utilisez Git avec `.gitignore`, les vidéos, `.npz` et checkpoints volumineux sont ignorés et doivent être transférés séparément dans `data/dataset_Aya_ASL/` et `outputs/`.)*
2. Sur le poste du binôme, ouvrir un terminal à la racine du dossier reçu, puis exécuter :
   ```powershell
   docker compose build
   docker compose up -d
   docker compose exec asl-med python -m unittest tests.test_paths test_full_landmark_pipeline -v
   ```

---

## 7. Limites connues

- **Webcam et affichage graphique (`cv2.imshow`) sous Windows** : Docker Desktop sous Windows n'expose pas directement la webcam Windows (DirectShow / `CAP_DSHOW`) ni un serveur X11/GUI par défaut dans le conteneur Linux. Le script temporaire `test_webcam_mediapipe.py` doit donc être exécuté localement sous Windows plutôt que dans Docker.
- **CPU uniquement** : l'image utilise PyTorch CPU (`torch==2.15.0+cpu`), sans accélération GPU CUDA.
- **Scripts historiques du dataset** : les scripts d'origine présents dans `data/dataset_Aya_ASL/scripts/` (ex. `train_video_baseline.py`, `preprocess_videos.py`, `build_dataset_aya_asl.py`) sont conservés à titre d'archive et n'ont pas été refactorisés pour `asl_med.paths`.
- **Dépendances des phases ultérieures** : les paquets API/UI/ASR (`starlette`, `uvicorn`, `websockets`, `streamlit`) sont répertoriés comme groupe optionnel `[project.optional-dependencies].future-ui-api` dans `pyproject.toml` et ne sont pas installés dans le socle Phase 5/6 actuel.
