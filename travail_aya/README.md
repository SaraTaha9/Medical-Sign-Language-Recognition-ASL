# Travail d'Aya : modèle 259 signes, épellation et landmarks médicaux

Ce dossier rassemble ce qui vient du projet **ASL Medical Translator** d'Aya. Il est séparé du reste du dépôt : rien en dehors de `travail_aya/` n'a été modifié.

## Contenu

| Dossier / fichier | Contenu |
|---|---|
| `modele/` | **Modèle de reconnaissance** (TCN, 259 signes isolés). `asl_model.pt` contient les poids, la liste des signes et la normalisation. `model_card.json` est la fiche détaillée. `comparison.json` compare les architectures essayées. `sign_library_gislr.*` contient les signes enregistrés que rejoue l'avatar. |
| `modele_epellation/` | **Modèle d'épellation** (CTC, lettres et chiffres). `fs_model.pt`, sa fiche `fs_model_card.json` et le journal d'entraînement `fs_log.json`. |
| `landmarks/` | **Landmarks médicaux** : les 549 vidéos du dataset médical (`data/dataset_Aya_ASL`), extraites avec MediaPipe Holistic. Fichiers `medical_positions.npz` et `medical_summary.json` (nombre de clips par signe et par split). |
| `asl_kit/` | Le code pour utiliser les modèles : architecture (`asl_train.py`), extraction et caractéristiques (`holistic.py`), prédiction (`recognizer.py`) et épellation (`fingerspell*.py`). |
| `exemple_video.py` | Exemple : reconnaître le signe d'une vidéo. |
| `requirements.txt` | Les versions des bibliothèques (Python 3.11). |

Les fichiers `.pt` et `.npz` sont normalement ignorés par le `.gitignore` du dépôt : ceux-ci ont été ajoutés exprès.

## Essai rapide

Depuis ce dossier :

```
pip install -r requirements.txt
python exemple_video.py ../data/dataset_Aya_ASL/videos/AYA000038.mp4
```

Le script affiche les 5 signes les plus probables (ici MEDICINE à 92 %). Les vidéos ne sont pas dans le dépôt : utilisez votre copie locale.

## Utilisation dans le code

```python
from asl_kit import Recognizer, extract_video

reco = Recognizer()                        # charge modele/asl_model.pt
frames, lm = extract_video("signe.mp4")    # landmarks MediaPipe Holistic
res = reco.predict_landmarks(frames, lm, topk=5)
# {"ok": True, "top": [{"gloss": "MEDICINE", "p": 0.92}, ...], ...}

from asl_kit.fingerspell import Fingerspeller
fs = Fingerspeller()                       # charge modele_epellation/fs_model.pt
res = fs.predict_landmarks(lm)             # {"ok": True, "top": [{"text": "...", "p": ...}], ...}
```

`lm` est un dictionnaire : `face` (T, 468, 3), `pose` (T, 33, 3), `left_hand` (T, 21, 3) et `right_hand` (T, 21, 3). Ce sont les coordonnées normalisées MediaPipe Holistic, avec NaN quand une partie n'est pas détectée. C'est le format Kaggle GISLR.

**Important :** les landmarks doivent venir de MediaPipe Holistic, extraits par `holistic.py`. Les landmarks de l'ancien pipeline (Pose landmarker + Hand landmarker, fichiers `extract_landmarks_pilot.py`…) ont un autre format : ces modèles ne marcheront pas avec eux.

## Format des landmarks médicaux (`landmarks/medical_positions.npz`)

| Clé | Forme | Contenu |
|---|---|---|
| `pos` | (549, 64, 148) float16 | Positions normalisées par image : main gauche 21×2, main droite 21×2, 13 points de pose ×2, 19 points du visage ×2. Centrées sur les épaules et mises à l'échelle par leur largeur. |
| `gap` | (549, 64) | Écart de temps entre deux images retenues |
| `lengths` | (549,) | Nombre d'images utiles par clip (64 au maximum, sous-échantillonnage uniforme) |
| `label` | (549,) | Signe (BLOOD, COUGH, DOCTOR…) |
| `split` | (549,) | train / validation / test, d'après `split_manifest.csv` (groupes sans fuite) |
| `asset_id`, `group_id` | (549,) | Lien vers `data/dataset_Aya_ASL/annotations` |

Pour retrouver les 300 caractéristiques que le modèle attend : `holistic.features_from_positions(pos[i, :n], gap[i, :n])`, avec `n = lengths[i]`.

## Performances (jeu de test, signeurs jamais vus)

**Reconnaissance (259 signes : 249 du quotidien GISLR, 9 médicaux, 1 commun)**

| Sous-ensemble | Exemples | Précision | Top 5 | Macro-F1 |
|---|---|---|---|---|
| Tous | 13 474 | 68,0 % | 87,5 % | 0,678 |
| Médical | 71 | 91,5 % | 100 % | 0,926 |

Le sous-ensemble médical ne compte que 71 vidéos : ce chiffre est moins fiable.

**Épellation** (Kaggle asl-fingerspelling, 3 520 phrases de test) : score 0,724, soit environ 28 % de caractères faux.

## Limites

- Les signes sont reconnus un par un : pas de phrases signées en continu.
- Les épaules doivent être visibles.
- Le vocabulaire est fixe. Les signes médicaux trop rares (ALLERGY, BREATHE, VOMIT, HELP… : 1 à 5 vidéos) ne sont pas dans le modèle.
- C'est un prototype de recherche, pas un dispositif médical.

## Licence

Les landmarks médicaux viennent de vidéos **WLASL** et **MS-ASL**, sous licence C-UDA, réservée à la recherche (voir `data/dataset_Aya_ASL/licenses/`). **Le dépôt doit rester privé.**
