# Prétraitement vidéo — baseline RGB

## Décision

Le premier pipeline d’apprentissage utilise des séquences d’images RGB. Pour chaque vidéo locale admissible, il échantillonne uniformément 16 images, les convertit en RGB, les redimensionne en 224 × 224 et les stocke en `uint8` dans un fichier NPZ compressé. Il conserve les indices d’images échantillonnés et le FPS dans le fichier. La normalisation en tenseurs flottants est laissée au chargeur du modèle afin d’éviter de dupliquer les données prétraitées.

Les points de repère MediaPipe ne sont pas calculés dans cette étape : leur extraction sera une variante expérimentale, car les repères seuls peuvent perdre des indices utiles (visage, orientation et apparence de la main). Les clips gardent une longueur temporelle fixe pour le premier baseline; aucune inversion, augmentation, recadrage centré sur le signe ou normalisation apprise n’est appliquée ici.

## Reproduction

Depuis la racine du dataset :

```bash
python -m pip install -r scripts/requirements-preprocessing.txt
python scripts/preprocess_videos.py
```

Options : `--frames 16`, `--size 224`, `--root chemin/vers/dataset_Aya_ASL`, `--output chemin/sortie`. Le dossier de sortie par défaut est `preprocessed/`, séparé en `train/`, `validation/` et `test/`. Un fichier NPZ est produit une seule fois par `asset_id`, selon `annotations/split_manifest.csv`; les lignes non admissibles sont ignorées. Le script arrête le traitement si un asset admissible apparaît dans plusieurs partitions.

Chaque NPZ contient `frames` de forme `(16, 224, 224, 3)` en ordre RGB et type `uint8`, `frame_indices`, `fps` et `color_space`. `preprocessing_manifest.csv` documente chaque asset traité, manquant ou illisible. Les erreurs restent dans le manifeste pour être vérifiées avant tout entraînement.

## Points de contrôle avant entraînement

- Contrôler les statuts du manifeste et le décodage visuel d’un échantillon de chaque partition.
- Confirmer que seuls les assets présents et admissibles de la partition sont écrits.
- Appliquer la conversion float et la normalisation choisie dans le pipeline modèle, avec paramètres constants ou calculés sur train seulement.
- Garder les augmentations aléatoires côté train uniquement; ne jamais augmenter validation/test.
- La configuration fixe 16 images est un baseline à évaluer; comparer ensuite des longueurs temporelles et une extraction de points de repère sur les mêmes partitions groupées.

La machine d’auteur ne disposait pas du module OpenCV au moment de la rédaction. Le script doit être exécuté après installation des dépendances pour produire les séquences; les contrôles statiques du script et les règles de séparation des groupes sont vérifiés séparément.
