# Entraînement sur Kaggle GPU — mode d'emploi

## Ce que tu dois faire une seule fois
1. **Compte vérifié** : kaggle.com → Settings → *Phone verification* (obligatoire pour obtenir un GPU).
2. **Règlement de la compétition** : https://www.kaggle.com/competitions/asl-signs → *Late Submission / Join* → accepter les règles. Les données GISLR deviennent alors attachables à un notebook.

## Option A — automatique (recommandée)
3. Kaggle → Settings → API → **Create New Token**. Place le fichier téléchargé dans `%USERPROFILE%\.kaggle\kaggle.json`. Je ne manipule pas le token moi-même.
4. Dis-moi ton pseudo Kaggle. J'exécute ensuite :
   ```powershell
   D:\conda_envs\asl-med\python.exe kaggle\build_notebook.py --user TON_PSEUDO
   D:\conda_envs\asl-med\Scripts\kaggle.exe datasets create -p kaggle_upload\asl-med-holistic
   D:\conda_envs\asl-med\Scripts\kaggle.exe kernels push -p kaggle\notebook
   D:\conda_envs\asl-med\Scripts\kaggle.exe kernels status TON_PSEUDO/asl-med-train
   D:\conda_envs\asl-med\Scripts\kaggle.exe kernels output TON_PSEUDO/asl-med-train -p outputs\kaggle_run1
   ```

## Option B — manuelle
3. kaggle.com → Datasets → **New Dataset** → glisser le dossier `kaggle_upload/asl-med-holistic/` → nom `asl-med-holistic` → Private → Create.
4. Code → **New Notebook** → File → *Import Notebook* → `kaggle/notebook/asl-med-train.ipynb`.
5. Panneau de droite : *Add Input* → compétition **asl-signs** + dataset **asl-med-holistic** ; *Accelerator* → **GPU T4 x2** (ou P100) ; *Internet* : off.
6. **Save Version → Save & Run All (Commit)**. Tu peux fermer le navigateur.
7. À la fin, onglet *Output* → télécharger `export/asl_model.pt` et `export/model_card.json` (et `comparison.json`), puis les copier dans `models/kaggle/` du projet.

## Reprendre un entraînement interrompu
Nouvelle version du notebook → *Add Input* → *Your Work* → **asl-med-train** (sortie de la version précédente) → Save & Run All.
Le script retrouve `runs/<archi>/last.pt` (poids, optimiseur, scheduler, historique) et le cache de features `cache/*.npz`, puis repart de la dernière époque terminée. Il s'arrête lui-même proprement après `--time-budget-h` heures (11 h par défaut, la limite Kaggle étant de 12 h).

## Durées estimées (T4)
- Featurisation des 94k clips : ~10–15 min (une seule fois, mise en cache).
- 4 architectures × 40 époques max (early stopping, patience 10) : quelques heures au total.
- Budget hebdomadaire Kaggle : ~30 h de GPU.

## Ce qui est produit
- `export/asl_model.pt` : architecture retenue (meilleure macro-F1 de **validation**), poids, liste des classes, normalisation, métriques val/test.
- `export/model_card.json` : comparaison des 4 architectures, split des signeurs, classes médicales gardées ou exclues.
- `runs/<archi>/per_class_f1_test.json` : F1 par signe sur le test.
