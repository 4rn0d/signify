# Signify

Signify est une application Flutter d’apprentissage de l’ASL (American Sign
Language), présentée directement dans une taverne avec Gragus. Elle propose
des exercices de langue des signes et peut utiliser la caméra pour reconnaître
les lettres épelées.

## Fonctionnalités actuelles

- Création de compte et connexion avec Firebase Authentication.
- Carte interactive de taverne et navigation vers les activités.
- Bibliothèque illustrée des 26 lettres de l’alphabet ASL.
- Exercices de reconnaissance, d’association et d’épellation.
- Entraînement ciblé ou libre avec suivi des tentatives et de la maîtrise.
- Profil, avatars, expérience (XP), quêtes, succès et classement.
- Reconnaissance des lettres par caméra avec un serveur Python local.

Le serveur comprend également une API expérimentale de reconnaissance de
signes isolés. Cette fonction nécessite des poids de modèle partagés séparément
et n’est pas encore intégrée aux parcours Flutter.

## Technologies

- **Application :** Flutter et Dart
- **Jeu :** Flame
- **Authentification et données :** Firebase Authentication et Cloud Firestore
- **Reconnaissance :** Python, MediaPipe, OpenCV et modèles d’apprentissage
  automatique

## Structure du dépôt

- `frontend/` — application Flutter, exercices, interface et jeu.
- `backend/` — serveur local de reconnaissance des lettres et des mots.
- `model/` — modèles et code Python pour l’entraînement, l’évaluation et la
  reconnaissance.
- [`model/README.md`](https://github.com/4rn0d/signify/blob/main/model/README.md) — documentation détaillée du projet de modèles.
- [`backend/README.md`](https://github.com/4rn0d/signify/blob/main/backend/README.md) — instructions détaillées pour configurer le serveur.

## Prérequis

- Flutter 3.47 ou ultérieur et Dart 3.13.5.
- Python 3.11 pour le serveur de reconnaissance des lettres.
- Un projet Firebase configuré pour Authentication et Firestore.
- Une caméra pour les exercices de reconnaissance. Sans serveur accessible,
  certains exercices permettent une validation manuelle.

## Lancer l’application

À la racine du dépôt, créez un environnement Python et installez les
dépendances du serveur :

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

pip install -r backend/requirements.txt
python backend/server.py --no-words

Le serveur des lettres écoute par défaut sur http://127.0.0.1:8000. Au
premier lancement, MediaPipe peut télécharger les ressources nécessaires à la
détection des mains.

Dans un autre terminal, lancez l’application Flutter :

cd frontend
flutter pub get
flutter run

L’application doit pouvoir joindre le serveur Python. Pour l’émulateur
Android, indiquez l’adresse de la machine hôte :

flutter run --dart-define=LETTER_SERVER=http://10.0.2.2:8000

Pour un téléphone connecté au même réseau Wi-Fi, démarrez le serveur en
l’exposant au réseau local :

python backend/server.py --host 0.0.0.0

Puis remplacez 10.0.2.2 par l’adresse IP locale de l’ordinateur :

flutter run --dart-define=LETTER_SERVER=http://<adresse-ip-locale>:8000

Reconnaissance des mots

La route POST /word du serveur peut classer une courte vidéo parmi un
vocabulaire de signes isolés. Elle nécessite un GPU NVIDIA et des poids de
modèle qui ne sont pas inclus dans le dépôt. Consultez backend/README.md
avant de l’activer.

Les poids associés au jeu de données ASL Citizen sont soumis à des conditions
de recherche et de redistribution. Ne les publiez pas et ne les intégrez pas
à une distribution publique ou commerciale.

Vérifications Flutter

Depuis frontend/ :

flutter analyze
flutter test

Langue des signes

Le contenu de reconnaissance concerne l’ASL, la langue des signes américaine.
L’ASL est une langue distincte de la langue des signes québécoise (LSQ) et des
langues des signes utilisées dans les pays francophones.
```
