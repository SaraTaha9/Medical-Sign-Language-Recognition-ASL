# Étude d’adaptation de SignFrame AI à dataset_Aya_ASL

## Conclusion

SignFrame AI peut servir de référence pour l’interface webcam, le suivi de la main, l’affichage des scores et la composition de texte. Son classifieur actuel ne peut pas être branché directement sur `dataset_Aya_ASL` : il reconnaît 24 lettres statiques apprises sur Sign Language MNIST, à partir d’images grises de main 28 × 28. Notre jeu contient des clips vidéo de signes médicaux, avec 30 glosses visées. Il faut donc remplacer la préparation des données, les étiquettes et la tête de classification; un modèle temporel devra être évalué.

Références examinées : [README SignFrame AI](https://github.com/tayyabastack/signframe-ai), [`src/model.py`](https://github.com/tayyabastack/signframe-ai/blob/main/src/model.py), [`src/dataset.py`](https://github.com/tayyabastack/signframe-ai/blob/main/src/dataset.py) et [`src/preprocessing.py`](https://github.com/tayyabastack/signframe-ai/blob/main/src/preprocessing.py).

## Écarts entre les deux systèmes

| Élément | SignFrame AI actuel | Projet ASL médical |
|---|---|---|
| Tâche | Épeler une lettre statique | Reconnaître un signe médical/glosse |
| Entrée modèle | Une image de main, niveaux de gris, 28 × 28 | Vidéo; baseline préparé en 16 frames RGB 224 × 224 |
| Sorties | 24 classes alphabétiques, J et Z exclues | 30 glosses canoniques prévues |
| Données | Sign Language MNIST et images de retour utilisateur | 549 clips locaux admissibles répartis par groupes |
| Temps | Prédiction image par image, stabilisée par vote | Le mouvement peut porter le sens; séquence temporelle à évaluer |

Le code de `src/dataset.py` suppose un CSV de pixels, une colonne `label` et le mapping alphabétique 0–23. Le prétraitement webcam recadre une main détectée, passe en niveaux de gris et produit `[1, 1, 28, 28]`. Changer seulement `nn.Linear(128, 24)` en 30 sorties laisserait ces hypothèses incompatibles avec les vidéos et les glosses.

## Adaptations nécessaires

1. **Contrat des étiquettes** : construire un `class_to_idx` explicite, trié et versionné à partir de `canonical_label`; ne pas réutiliser le mapping A–Z. Sauvegarder ce mapping avec chaque checkpoint et le réutiliser à l’inférence.
2. **Chargeur vidéo** : lire `annotations/split_manifest.csv`, n’utiliser que `training_eligible=true`, ouvrir une séquence préparée par `scripts/preprocess_videos.py` et retourner `(frames, class_index)`. Agréger une seule fois par asset et conserver les partitions groupées existantes.
3. **Modèle** : remplacer le CNN mono-image par un encodeur spatial appliqué à chaque frame et une couche temporelle (GRU ou convolution temporelle), avec une sortie dimensionnée au vocabulaire effectivement entraîné. Conserver le CNN 28 × 28 comme comparaison statique uniquement; tout transfert de ses poids doit être une expérience distincte comparée à une initialisation aléatoire.
4. **Entraînement** : sélectionner le meilleur checkpoint sur la perte validation; rapporter macro-F1, balanced accuracy, rappel par classe et matrice de confusion en plus de l’exactitude. Traiter le déséquilibre avec pondération ou échantillonnage calculé sur train seulement. Validation et test ne doivent pas subir d’augmentation aléatoire.
5. **Application webcam** : remplacer la prédiction de caractère par une prédiction de gloss à partir d’un tampon de séquences temporelles; vérifier le même ordre couleur, redimensionnement et cadence qu’à l’entraînement. Adapter la composition pour insérer un mot/glosse plutôt qu’une lettre, et tester le comportement d’absence de signe et d’incertitude.

## Vocabulaire d’un premier baseline

Les 549 médias admissibles couvrent 27 des 30 glosses. `DENTIST`, `HEALTH` et `THERAPY` n’ont aucun média local admissible. En outre, beaucoup de classes restantes n’ont que 1 à 5 clips répartis dans les partitions; un score 30 classes serait trompeur.

Un premier essai restreint aux 10 classes avec au moins 25 clips train et au moins 5 clips dans chacun des jeux validation et test est possible :

| Glosse | Train | Validation | Test |
|---|---:|---:|---:|
| BLOOD | 26 | 6 | 6 |
| COUGH | 25 | 6 | 6 |
| DIZZY | 25 | 5 | 5 |
| DOCTOR | 62 | 13 | 13 |
| HEADACHE | 31 | 6 | 6 |
| HOSPITAL | 58 | 13 | 13 |
| MEDICINE | 30 | 6 | 6 |
| NURSE | 26 | 5 | 5 |
| PAIN | 26 | 5 | 5 |
| SICK | 31 | 6 | 6 |

Ce seuil fournit un **prototype de faisabilité seulement**, pas une couverture suffisante pour un système fiable. Il faut recueillir davantage de clips et de signataires pour étendre les classes et évaluer la généralisation. Le split évite les fuites par les clés connues; le corpus `akasheroor_asl` ne fournit toutefois pas de `signer_id`, donc le contrôle inter-signataires n’est pas complet.

## Décision proposée

Réutiliser les composants d’interface et d’interaction de SignFrame AI comme inspiration; entraîner un nouveau classifieur temporel sur les dix classes admissibles du premier prototype, après exécution du prétraitement. Garder les 30 glosses comme vocabulaire cible du projet, mais ne pas annoncer une reconnaissance 30 classes avant d’avoir des médias séparés train/validation/test pour toutes les classes. Le checkpoint de lettres SignFrame ne doit pas être présenté comme un modèle déjà adapté à la reconnaissance de signes médicaux.
