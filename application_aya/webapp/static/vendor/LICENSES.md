# Bibliothèques tierces (téléchargées le 19/12/2026 depuis cdn.jsdelivr.net, avec accord)
| Fichier | Projet | Version | Licence |
|---|---|---|---|
| three/ | three.js | r160 (0.160.0) | MIT (three/LICENSE) |
| three-vrm.module.js | @pixiv/three-vrm | 2.1.0 | MIT (three-vrm.LICENSE) |
| kalidokit.es.js | kalidokit (yeemachine) | 1.1.5 | MIT (en-tête du fichier, package.json) |
Le modèle d'avatar `avatar.vrm` est fourni par l'utilisateur : licence à vérifier sur VRoid Hub.

## Avatar humain réaliste (ajouté le 20/12/2026)
| Fichier | Source | Licence |
|---|---|---|
| avatar_human.glb | Microsoft Rocketbox, `Assets/Avatars/Professions/Medical_Female_01` (version `_facial` : 52 blendshapes ARKit), https://github.com/microsoft/Microsoft-Rocketbox | MIT, © 2020 Microsoft (avatar_human.LICENSE) |

Conversion FBX -> GLB avec Blender 5.3 : `scripts/convert_avatar.py` (textures réduites à 1024 px,
cartes spéculaires retirées). Les fichiers sources (FBX, TGA) sont dans `assets/avatar_src/` (hors dépôt).
L'avatar ne contient aucune animation : tous les mouvements viennent des landmarks enregistrés.
