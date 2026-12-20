# ASL Medical Translator : lancer l'application avec Docker

*Aya Adrif & Sara Taha*

L'application complète tient dans une seule image Docker : le serveur, l'interface web, les modèles entraînés (reconnaissance de 259 signes, épellation) et l'avatar 3D. Rien d'autre n'est à installer.

## 1. Prérequis

- **Docker Desktop**, gratuit : https://www.docker.com/products/docker-desktop/. Une fois installé, ouvrez-le et attendez qu'il indique *Engine running*.
- **Google Chrome ou Microsoft Edge**, pour la caméra, la dictée et la voix.
- **Une webcam**, pour la partie ASL → texte.
- **Environ 4 Go d'espace disque libre.**

## 2. Charger l'image (une seule fois)

Dans un terminal (PowerShell sous Windows, Terminal sous macOS), placé dans le dossier qui contient le fichier reçu :

```
docker load -i asl-medical-translator.tar.gz
```

## 3. Lancer l'application

```
docker run --rm -p 8000:8000 -v asl-data:/data --name asl-med asl-medical-translator:1.0
```

Ouvrez ensuite **http://localhost:8000** dans Chrome ou Edge. Le premier démarrage prend environ 20 secondes, le temps de charger les modèles.

Pour arrêter l'application : `Ctrl+C` dans le terminal, ou `docker stop asl-med`.

## 4. Utilisation

1. **Créer un compte médecin** : nom, identifiant et mot de passe d'au moins 8 caractères.
2. **Créer ou choisir un patient** et saisir le motif de la consultation.
   - Le nom, le prénom, la date de naissance et le téléphone sont obligatoires.
   - Le numéro de dossier est attribué automatiquement.
3. **Traduction en direct** : les deux sens sont sur le même écran.
   - **ASL → Texte / Voix** : cliquez sur « Démarrer la caméra » et autorisez l'accès. Le patient signe face à la caméra, mains et épaules visibles.
   - **Texte / Voix → ASL** : écrivez ou dictez une phrase en anglais ; l'avatar la signe.
4. **Historique** : chaque traduction est enregistrée dans la consultation du patient.
5. **Langue de l'interface** : drapeaux FR / ع / EN en haut de l'écran. Les signes restent en ASL et la voix reste en anglais américain.

Pour tester rapidement, l'onglet **Vocabulaire médical** permet de voir l'avatar signer chaque mot disponible.

## 5. Données et confidentialité

- **L'image ne contient aucune donnée de médecin ou de patient.** Les comptes, dossiers et historiques créés pendant vos essais sont stockés uniquement sur votre ordinateur, dans le volume Docker `asl-data`. Ils sont conservés d'un lancement à l'autre.
- **Pour tout effacer :** `docker volume rm asl-data`
- **Les mots de passe** sont stockés sous forme hachée (scrypt).

## 6. Option : traduction par l'IA Claude

Sans clé, l'application traduit avec des règles locales. Pour activer la traduction probabiliste par Claude (API Anthropic, payante à l'usage) :

```
docker run --rm -p 8000:8000 -v asl-data:/data -e ANTHROPIC_API_KEY=votre_cle asl-medical-translator:1.0
```

Activez-la ensuite dans **Aide et à propos → IA Claude**. Les glosses et les phrases sont alors envoyées à Anthropic.

## 7. Limites connues

- **Reconnaissance** : 259 signes ; macro-F1 de 0,68 et top-5 de 87 % sur des signeurs absents de l'entraînement. La partie médicale ne compte que 71 exemples de test.
- **Avatar** : il rejoue des enregistrements réels de signes isolés. Il n'y a pas de grammaire ASL complète et l'avatar n'épelle pas encore.
- **Épellation** : environ 28 % d'erreurs par caractère.
- **Usage** : c'est un prototype académique. Il ne remplace ni un interprète qualifié ni un dispositif médical certifié.
- **Mac à puce Apple (M1, M2…)** : l'image est construite pour les processeurs Intel/AMD (amd64). Docker la fait tourner en émulation, donc plus lentement. La reconnaissance par caméra peut y être saccadée.

## Dépannage

- **« port is already allocated »** : le port 8000 est déjà utilisé. Remplacez `-p 8000:8000` par `-p 8080:8000` et ouvrez http://localhost:8080.
- **La caméra ne s'allume pas** : utilisez bien l'adresse `http://localhost:…`, car le navigateur bloque la caméra sur une autre adresse non sécurisée. Autorisez ensuite la caméra via l'icône dans la barre d'adresse.
