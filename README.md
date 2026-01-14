# 🧠 TP4: Advanced Vision, Segmentation, and 3D Data

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/downloads/release/python-3100/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org/)
[![MLflow](https://img.shields.io/badge/MLflow-2.10-blue.svg)](https://mlflow.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**École Nationale Supérieure Polytechnique de Yaoundé (ENSPY)**  
Département de Génie Informatique - 5GI  
**Matière :** Intelligence Artificielle  
**Instructeur :** Dr. Louis Fippo Fitime

**Auteur :** TCHASSI DANIEL  
**Matricule :** 21P073

---

## 🎯 Objectifs d'Apprentissage

Ce projet met en pratique les concepts de vision par ordinateur avancée dans le cadre du TP4. Les objectifs sont de :
- **Maîtriser** la tâche de segmentation sémantique et l'architecture U-Net.
- **Implémenter** des métriques spécifiques à la segmentation (IoU, Dice).
- **Appliquer** les meilleures pratiques MLOps avec le suivi d'expériences MLflow.
- **Comprendre** les concepts et l'implémentation des convolutions 3D (Conv3D) pour les données volumétriques.
- **Reconnaître** les défis spécifiques aux données d'imagerie médicale.

---

## 📁 Structure du Projet

Le projet a été restructuré pour la modularité, en séparant le code réutilisable, les scripts d'exercices et le rapport.

```text
.
├── .github/workflows/
│   └── tp4-segmentation-training.yml # Workflow CI/CD pour l'entraînement
├── exercises/
│   ├── exercise_1_unet.py    # Script pour l'exercice 1 (U-Net Segmentation)
│   └── exercise_2_conv3d.py  # Script pour l'exercice 2 (Conv3D Classification)
├── src/
│   ├── data_simulation.py    # Génération de données synthétiques 2D et 3D
│   ├── metrics.py            # Métriques de segmentation (Dice, IoU)
│   ├── models.py             # Architectures des modèles (U-Net, Conv3D)
│   └── tracking.py           # Utilitaires pour le suivi MLflow
├── .gitignore
├── README.md
├── requirements.txt
└── main.py                   # Point d'entrée pour exécuter les exercices
```

---

## 🚀 Contenu des Exercices du TP

### Exercice 1 : Architecture U-Net pour la Segmentation
- **Fichier :** `exercises/exercise_1_unet.py`
- **Objectif :** Construire et entraîner une architecture U-Net pour la segmentation sémantique d'images médicales simulées.
- **Expérience MLflow :** `TP4_Exercise1_UNet_Segmentation`

### Exercice 2 : Classification de Données Volumétriques avec Conv3D
- **Fichier :** `exercises/exercise_2_conv3d.py`
- **Objectif :** Implémenter et entraîner un réseau de neurones convolutifs 3D pour classifier des données volumétriques (scans 3D simulés).
- **Expérience MLflow :** `TP4_Exercise2_Conv3D_Classification`

---

## 🛠️ Installation et Utilisation

### 1. Prérequis
- Python 3.10+
- Un environnement virtuel (recommandé)
- Accès à un serveur MLflow (local ou distant)

### 2. Installation
```bash
# Clonez le dépôt et naviguez dans le dossier
git clone <votre-url-de-repo> && cd <nom-du-repo>

# Créez et activez un environnement virtuel
python3 -m venv venv && source venv/bin/activate

# Installez les dépendances
pip install -r requirements.txt
```

### 3. Configuration de l'Environnement (`.env`)
Avant de lancer un exercice, vous pouvez configurer la connexion à votre serveur MLflow. Pour cela, créez un fichier nommé `.env` à la racine du projet. Ce fichier contiendra les variables d'environnement nécessaires.

Voici un exemple de contenu pour votre fichier `.env` :
```env
# Adresse de votre serveur MLflow (obligatoire si non local)
MLFLOW_TRACKING_URI=http://localhost:5000

# ----- Authentification (si votre serveur MLflow est protégé) -----
# MLFLOW_TRACKING_USERNAME=votre_nom_utilisateur
# MLFLOW_TRACKING_PASSWORD=votre_mot_de_passe

# ----- Stockage des artefacts sur un serveur S3/MinIO (option avancée) -----
# MLFLOW_S3_ENDPOINT_URL=http://localhost:9000
# AWS_ACCESS_KEY_ID=minioadmin
# AWS_SECRET_ACCESS_KEY=minioadmin
```
**Note :** Si `MLFLOW_TRACKING_URI` n'est pas défini, MLflow écrira les résultats localement dans un répertoire `mlruns`.

### 4. Exécution des Exercices
Le script `main.py` est le point d'entrée central.
- **Lancer l'Exercice 1 (U-Net) :**
  ```bash
  python3 main.py --exercise 1
  ```
- **Lancer l'Exercice 2 (Conv3D) :**
  ```bash
  python3 main.py --exercise 2
  ```

---

## 📊 Suivi des Expériences avec MLflow

Chaque exécution d'un exercice est enregistrée dans une expérience MLflow dédiée. Vous pouvez y visualiser :
- Les **paramètres** utilisés (nombre d'époques, taille du batch, etc.).
- Les **métriques** d'entraînement et de validation (perte, dice\_coeff, iou\_metric, précision...).
- Les **artefacts** générés, comme le résumé du modèle.

Accédez à votre interface MLflow pour analyser et comparer les résultats de vos expériences.

---

## 🤖 Intégration Continue (CI/CD)

Le workflow `.github/workflows/tp4-segmentation-training.yml` est configuré pour lancer automatiquement les deux exercices à chaque `push` sur la branche `main`. Cela garantit que le code d'entraînement reste fonctionnel et reproductible.

---
## ⚖️ Licence

Ce projet est distribué sous la licence MIT. Voir le fichier [LICENSE](LICENSE) pour plus d'informations.