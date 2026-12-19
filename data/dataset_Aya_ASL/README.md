# dataset_Aya_ASL

Jeu de données unifié pour la reconnaissance de signes médicaux en ASL. Il rassemble les vidéos locales du projet, le sous-ensemble médical MS-ASL et les annotations médicales candidates de WLASL.

## Contenu fusionné

- **1 243 lignes d’annotation**, **30 glosses** et **552 fichiers vidéo locaux uniques** (environ 280 Mo).
- Corpus local du projet : 462 lignes source. Les fichiers identiques sont stockés une seule fois; deux écarts de nombre d’images restent signalés.
- ASL_medical.zip : 457 annotations des 15 classes médicales dérivées de MS-ASL. Elles sont représentées une seule fois.
- MS-ASL complet : ajout des 13 exemples DIZZY absents du zip médical. Les vidéos ne sont pas dans le package téléchargé; leurs URLs et annotations sont conservées, sans télécharger les clips.
- WLASL : 311 annotations candidates sur 26 glosses médicales. 102 fichiers vidéo locaux ont pu être lus (101 MP4 et un flux vidéo WebM). Dix contenus sont identiques à des vidéos du corpus local et partagent le même fichier. Les vidéos absentes ou illisibles restent visibles dans le manifeste.
- Le vocabulaire général hors du sous-ensemble médical n’est pas importé. Les sources complètes MS-ASL/WLASL comprennent des classes générales qui dépassent le périmètre du projet médical.

## Fichiers

- videos/ : un fichier par contenu vidéo unique, nom référencé dans assets.csv.
- annotations/samples.csv : toutes les annotations retenues, avec provenance, URL, gloss, temps ou images, signataire, asset local et statut média.
- annotations/assets.csv : inventaire physique des vidéos, SHA-256, dimensions et provenance.
- annotations/class_summary.csv : effectifs par gloss et par source.
- annotations/split_manifest.csv : affectation train/validation/test par annotation, identifiant de groupe et indicateur d’éligibilité.
- annotations/split_groups.csv et annotations/split_summary.json : récapitulatifs des groupes et des partitions.
- scripts/create_grouped_splits.py : génération reproductible des partitions (graine 42).
- annotations/media_audit.csv : doublons exacts, écarts de nombre d’images et fichiers WLASL non vidéo.
- dataset_summary.json : bilan global.
- licenses/ : accords reçus avec les packages MS-ASL et WLASL.
- scripts/build_dataset_aya_asl.py : script de construction local.

## Préparer l’apprentissage

Les partitions originales restent dans source_split. Les affectations groupées sont dans annotations/split_manifest.csv; la colonne training_split de samples.csv reste vide pour préserver le manifeste source. Reproduction : python scripts/create_grouped_splits.py. La graine 42 produit 70 % train, 15 % validation et 15 % test. Les lignes liées par source_video_key, asset_id ou signataire connu restent ensemble; les 1 243 annotations forment 579 groupes et aucun de ces identifiants ne traverse les partitions.

PAIN et HURT restent deux glosses distinctes en attendant une validation par une personne compétente en ASL. Les labels issus des noms de fichiers ou annotations n’ont pas tous été vérifiés linguistiquement. Un statut media présent indique qu’un premier décodage a réussi; il ne valide pas le signe ni toute la séquence.

## Contrôle de disponibilité des références vidéo

Contrôle réseau effectué le **2026-11-16** sur **424 URLs uniques** associées aux annotations sans média local ou signalées comme illisibles. Résultat par URL : 169 références vidéo dont les métadonnées sont accessibles, 95 réponses HTTP 404, 51 vidéos YouTube indisponibles, 15 privées/restreintes, 56 bloquées par une demande de connexion ou un contrôle anti-bot, 17 erreurs TLS et 21 réponses HTTP accessibles dont le type de contenu n’a pas confirmé qu’il s’agissait d’une vidéo. Aucun clip n’a été téléchargé pendant ce contrôle. Le détail par annotation est dans `annotations/url_availability_audit.csv`; les catégories non vérifiées doivent être revues depuis un accès normal au service.

## Conditions d’usage et sources

Les accords C-UDA joints encadrent l’usage computationnel, l’attribution et la redistribution en aval. Le document MS-ASL inclus porte la mention « Annotated-Discussion-DRAFT-20190722 ». Les sources déclinent leurs garanties et ne prétendent pas posséder les droits sur chaque vidéo d’origine. Conserver ce jeu dans le cadre de recherche autorisé; vérifier les conditions applicables avant de partager ou publier des vidéos, données ou modèles.

- MS-ASL : Vaezi Joze et Koller, BMVC 2019; Microsoft Research : https://www.microsoft.com/en-us/research/project/ms-asl/.
- WLASL : Li et al., WACV 2020; dépôt : https://github.com/dxli94/WLASL.
- Vidéos locales initiales : akasheroor/American-Sign-Language-Dataset, importées depuis le cache du projet.
