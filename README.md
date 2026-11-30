# 🌾 Détection et Prédiction des Maladies du Blé Tendre par IA

**Prototype de mémoire M2 Data Science**  
Architecture hybride : Federated Learning (Flower) + Détection visuelle (MobileNetV2) + Risque phytosanitaire (ML climatique)

---

## 📋 Table des matières

1. [Présentation du projet](#présentation)
2. [Structure des fichiers](#structure)
3. [Installation de l'environnement](#installation)
4. [Téléchargement du dataset](#dataset)
5. [Lancement des scripts dans l'ordre](#exécution)
6. [Description des modules](#modules)
7. [Résultats attendus](#résultats)
8. [Dépannage](#dépannage)

---

## 🎯 Présentation du projet <a name="présentation"></a>

Ce prototype combine deux modules complémentaires :

| Module | Technologie | Objectif |
|--------|-------------|----------|
| **Détection visuelle** | MobileNetV2 + Flower FL | Classifier les maladies du blé depuis des images (5 classes) |
| **Prédiction climatique** | Random Forest + Gradient Boosting | Prédire le risque de septoriose à partir de données météo |

**Architecture Federated Learning** : 5 clients simulés (exploitations agricoles régionales), 10 rounds de fédération, comparaison FedAvg vs FedProx.

---

## 📁 Structure des fichiers <a name="structure"></a>

```
projet_ble/
├── data/
│   └── wheat_dataset/          # Dataset téléchargé (à remplir)
│       ├── Healthy/
│       ├── Septoria/
│       ├── Yellow_Rust/
│       ├── Brown_Rust/
│       └── Mildew/
├── src/
│   ├── data_preprocessing.py   # Étape 1 : Prétraitement & augmentation
│   ├── train_centralized.py    # Étape 2 : Entraînement centralisé (baseline)
│   ├── task.py                 # Étape 3 : Modèle partagé FL (modèle + fonctions)
│   ├── client_app.py           # Étape 3 : Client Flower
│   ├── server_app.py           # Étape 3 : Serveur FedAvg
│   ├── server_fedprox.py       # Étape 3 : Serveur FedProx + comparaison
│   ├── explainability.py       # Étape 4 : Visualisations Grad-CAM
│   └── climate_risk_model.py   # Étape 5 : Prédiction du risque phytosanitaire
├── results/
│   ├── centralized/            # Courbes, métriques, modèle sauvegardé
│   ├── federated/              # Métriques de convergence FL
│   ├── explainability/         # Visualisations Grad-CAM
│   └── climate/                # Résultats modèles climatiques
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation de l'environnement <a name="installation"></a>

### Prérequis

- Python 3.10 ou 3.11
- pip ≥ 23.0
- Optionnel : GPU NVIDIA avec CUDA (sinon le CPU est utilisé automatiquement)

### Création de l'environnement virtuel

```bash
# Création et activation
python -m venv venv_ble

# Linux / macOS
source venv_ble/bin/activate

# Windows
venv_ble\Scripts\activate
```

### Installation des dépendances

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note GPU** : Si vous avez un GPU NVIDIA, installez PyTorch avec CUDA :
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
> ```

### Vérification de l'installation

```python
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
python -c "import flwr; print(f'Flower {flwr.__version__}')"
```

---

## 📦 Téléchargement du dataset <a name="dataset"></a>

### Dataset utilisé

**Wheat Disease Dataset Small** — Kaggle  
URL : `https://www.kaggle.com/datasets/yasserhessein/wheat-disease-dataset-small`  
Classes : `Yellow Rust`, `Brown Rust`, `Septoria`, `Mildew`, `Healthy` (999 images)

### Option A : Via l'API Kaggle (recommandé)

```bash
# 1. Installer l'API Kaggle
pip install kaggle

# 2. Créer le fichier de configuration
mkdir -p ~/.kaggle
# Copier votre kaggle.json dans ~/.kaggle/kaggle.json
# (téléchargeable depuis kaggle.com → Account → Create API Token)
chmod 600 ~/.kaggle/kaggle.json

# 3. Télécharger et décompresser
kaggle datasets download -d yasserhessein/wheat-disease-dataset-small
unzip wheat-disease-dataset-small.zip -d data/wheat_dataset/
```

### Option B : Téléchargement manuel

1. Se connecter sur [kaggle.com](https://www.kaggle.com)
2. Aller sur la page du dataset et cliquer sur **Download**
3. Décompresser l'archive dans `data/wheat_dataset/`
4. Vérifier que la structure est :
   ```
   data/wheat_dataset/
   ├── Healthy/       (ou healthy/)
   ├── Septoria/
   ├── Yellow Rust/
   ├── Brown Rust/
   └── Mildew/
   ```

> **⚠️ Important** : Le script `data_preprocessing.py` détecte automatiquement les sous-dossiers. La casse du nom de dossier n'a pas d'importance.

### Option C : Dataset de secours PlantVillage

Si le dataset Kaggle est inaccessible, utilisez le subset blé de PlantVillage :

```python
# Dans data_preprocessing.py, remplacer collect_image_paths() par :
from torchvision.datasets import ImageFolder
dataset = ImageFolder(root="data/wheat_dataset/")
# PlantVillage : téléchargeable via https://github.com/spMohanty/PlantVillage-Dataset
```

---

## 🚀 Lancement des scripts dans l'ordre <a name="exécution"></a>

> Toutes les commandes sont à exécuter depuis la racine du projet (`projet_ble/`).

### Étape 1 — Prétraitement des données

```bash
python src/data_preprocessing.py
```

✅ Vérifie le dataset, affiche les statistiques et poids de classes.  
📁 Génère : `results/centralized/dataset_metadata.json`

---

### Étape 2 — Entraînement centralisé (baseline)

```bash
python src/train_centralized.py
```

⏱️ Durée estimée : 20-40 min (CPU) / 5-10 min (GPU)  
📁 Génère dans `results/centralized/` :
- `best_model.pth` — Meilleur modèle
- `courbes_phase_1.png` / `courbes_phase_2.png` — Courbes d'apprentissage
- `matrice_confusion.png`
- `metrics.json`

---

### Étape 3 — Federated Learning avec Flower

#### 3a. Simulation FedAvg en mode IID

```bash
python src/server_app.py --mode iid
```

#### 3b. Simulation FedAvg en mode Non-IID

```bash
python src/server_app.py --mode non_iid
```

#### 3c. Simulation FedProx + comparaison

```bash
# Nécessite d'avoir exécuté 3b au préalable
python src/server_fedprox.py
```

⏱️ Durée estimée par simulation : 10-30 min  
📁 Génère dans `results/federated/` :
- `metrics_fedavg_iid.json` / `metrics_fedavg_non_iid.json`
- `metrics_fedprox_mu0.1_non_iid.json`
- `convergence_*.png`
- `comparaison_fedavg_fedprox_non_iid.png`

---

### Étape 4 — Explicabilité Grad-CAM

```bash
# Nécessite que train_centralized.py ait été exécuté
python src/explainability.py
```

📁 Génère dans `results/explainability/` :
- `gradcam_<classe>.png` — Une image par classe
- `gradcam_toutes_classes.png` — Vue d'ensemble

---

### Étape 5 — Module climatique

```bash
python src/climate_risk_model.py
```

⏱️ Durée estimée : 2-5 min  
📁 Génère dans `results/climate/` :
- `dataset_climatique.csv`
- `courbes_roc.png`
- `matrices_confusion.png`
- `importance_variables.png`
- `risque_temporel.png`
- `resultats_climate.json`

---

## 📖 Description des modules <a name="modules"></a>

### `data_preprocessing.py`

- Chargement et validation du dataset depuis `data/wheat_dataset/`
- Augmentation : rotation ±30°, flip H/V, luminosité/contraste, crop aléatoire
- Normalisation ImageNet (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- Gestion du déséquilibre de classes par poids inversement proportionnels
- Division stratifiée 70/15/15

### `train_centralized.py`

- MobileNetV2 pré-entraîné sur ImageNet
- Phase 1 : Tête de classification gelée (10 epochs, lr=1e-3)
- Phase 2 : Fine-tuning 3 dernières couches (10 epochs, lr=1e-4)
- Optimiseur AdamW + CosineAnnealingLR
- Sauvegarde du meilleur modèle par accuracy de validation

### `task.py` + `client_app.py` + `server_app.py`

- Architecture FL avec Flower (simulation locale multi-clients)
- 5 clients simulant des exploitations agricoles régionales
- Partitionnement IID et Non-IID
- Stratégie FedAvg : 10 rounds, 2 epochs locales

### `server_fedprox.py`

- FedProx avec coefficient proximal μ=0.1
- Comparaison des courbes de convergence vs FedAvg sur scénario Non-IID

### `explainability.py`

- Grad-CAM sur la dernière couche convolutive de MobileNetV2 (`features[-1][0]`)
- Superposition colorimétrique (jet colormap) sur l'image originale
- Une visualisation par classe de maladie

### `climate_risk_model.py`

- Données synthétiques : 3 ans × 5 zones françaises (blé tendre)
- Variable cible : règle agronomique INRAE (humidité + précipitations + température, 3 jours)
- Features : météo brute + moyennes glissantes 3j et 7j
- Random Forest (200 arbres) + Gradient Boosting (200 estimateurs)

---

## 📊 Résultats attendus <a name="résultats"></a>

| Module | Métrique cible |
|--------|---------------|
| Centralisé | Accuracy test > 75%, F1-macro > 0.70 |
| FedAvg IID | Convergence stable en 5-7 rounds |
| FedAvg Non-IID | Convergence plus lente, variance plus élevée |
| FedProx Non-IID | Convergence plus rapide/stable vs FedAvg |
| Climatique RF | AUC-ROC > 0.85 |
| Climatique GB | AUC-ROC > 0.88 |

---

## 🔧 Dépannage <a name="dépannage"></a>

**Erreur `ModuleNotFoundError: No module named 'pytorch_grad_cam'`**
```bash
pip install grad-cam  # Le paquet PyPI s'appelle grad-cam
```

**Erreur de mémoire pendant la simulation FL**
```python
# Dans server_app.py, réduire le nombre de clients ou de rounds :
NUM_CLIENTS = 3
NUM_ROUNDS  = 5
```

**Erreur `CUDA out of memory`**
```python
# Dans train_centralized.py, réduire la taille des batches :
BATCH_SIZE = 16  # au lieu de 32
```

**Flower version incompatible**
```bash
# Forcer la version compatible :
pip install "flwr[simulation]>=1.5.0,<2.0.0"
```

**Dataset non trouvé**  
Vérifiez que les images sont bien dans `data/wheat_dataset/<Classe>/` et que les sous-dossiers contiennent au moins 10 images chacun.

---

## 📚 Références

- **Flower (flwr)** : [flower.dev](https://flower.dev)
- **MobileNetV2** : Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018
- **FedAvg** : McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*, AISTATS 2017
- **FedProx** : Li et al., *Federated Optimization in Heterogeneous Networks*, MLSys 2020
- **Grad-CAM** : Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017
- **Septoriose** : INRAE, *Zymoseptoria tritici — Épidémiologie et gestion*, 2022

---

*Prototype réalisé dans le cadre d'un mémoire M2 Data Science — Détection des maladies du blé tendre par Federated Learning*
