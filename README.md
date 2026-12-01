# Détection et Prédiction des Maladies du Blé Tendre par IA

**Prototype de mémoire M2 Data Science**  
Architecture hybride : Federated Learning (Flower) + Détection visuelle (MobileNetV2) + Risque phytosanitaire (ML climatique)

---

## Table des matières

1. [Présentation du projet](#présentation)
2. [Structure des fichiers](#structure)
3. [Installation de l'environnement](#installation)
4. [Téléchargement du dataset](#dataset)
5. [Lancement des scripts dans l'ordre](#exécution)
6. [Description des modules](#modules)
7. [Résultats obtenus](#résultats)
8. [Dépannage](#dépannage)

---

## Présentation du projet <a name="présentation"></a>

Ce prototype combine deux modules complémentaires :

| Module | Technologie | Objectif |
|--------|-------------|----------|
| **Détection visuelle** | MobileNetV2 + Federated Learning (FedAvg / FedProx) | Classifier les maladies du blé depuis des images (5 classes) |
| **Prédiction climatique** | Random Forest + Gradient Boosting | Prévoir le risque de septoriose à J+1..J+3 à partir de données météo |

**Architecture Federated Learning** : 5 clients simulés (exploitations agricoles régionales), 10 rounds de fédération, scénarios IID et Non-IID, comparaison FedAvg vs FedProx. La simulation reproduit le protocole FedAvg de manière séquentielle (sans Ray, compatible Windows).

---

## Structure des fichiers <a name="structure"></a>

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
│   ├── client_app.py           # Client Flower (non utilisé par la simulation séquentielle)
│   ├── server_app.py           # Étape 3 : Simulation FedAvg (IID / Non-IID)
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

## Installation de l'environnement <a name="installation"></a>

### Prérequis

- Python 3.14 (prototype développé et testé avec Python 3.14.6)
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

## Téléchargement du dataset <a name="dataset"></a>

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

> **Important** : Le script `data_preprocessing.py` détecte automatiquement les sous-dossiers. La casse du nom de dossier n'a pas d'importance.

### Option C : Dataset de secours PlantVillage

Si le dataset Kaggle est inaccessible, utilisez le subset blé de PlantVillage :

```python
# Dans data_preprocessing.py, remplacer collect_image_paths() par :
from torchvision.datasets import ImageFolder
dataset = ImageFolder(root="data/wheat_dataset/")
# PlantVillage : téléchargeable via https://github.com/spMohanty/PlantVillage-Dataset
```

---

## Lancement des scripts dans l'ordre <a name="exécution"></a>

> Toutes les commandes sont à exécuter depuis la racine du projet (`projet_ble/`).

### Étape 1 — Prétraitement des données

```bash
python src/data_preprocessing.py
```

Vérifie le dataset, affiche les statistiques et poids de classes.  
Génère : `results/centralized/dataset_metadata.json`

---

### Étape 2 — Entraînement centralisé (baseline)

```bash
python src/train_centralized.py
```

Durée estimée : 20-40 min (CPU) / 5-10 min (GPU)  
Génère dans `results/centralized/` :
- `best_model.pth` — Meilleur modèle
- `courbes_phase_1.png` / `courbes_phase_2.png` — Courbes d'apprentissage
- `matrice_confusion.png`
- `metrics.json`

Variante « même recette que le FL » (réseau entièrement entraînable, AdamW lr=1e-4, batch 16, 20 epochs), qui sert de référence pour mesurer le coût de la fédération :

```bash
python src/train_centralized.py --full    # ~60 min sur CPU, résultats dans results/centralized_full/
```

---

### Étape 3 — Federated Learning (simulation FedAvg / FedProx)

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

Durée estimée par simulation : environ 40 min sur CPU (8 cœurs). Désactiver la mise en veille de l'ordinateur pendant l'exécution.  
Option `--rounds N` pour un test rapide (ex. `--rounds 1`).  
Génère dans `results/federated/` :
- `metrics_fedavg_iid.json` / `metrics_fedavg_non_iid.json`
- `metrics_fedprox_mu0.1_non_iid.json`
- `convergence_*.png`
- `comparaison_fedavg_fedprox_non_iid.png`

---

### Étape 4 — Explicabilité Grad-CAM

```bash
# Nécessite que train_centralized.py ait été exécuté
python src/explainability.py
# ou pour un autre modèle :
python src/explainability.py --model results/centralized_full/best_model.pth
```

Génère dans `results/explainability/` :
- `gradcam_<classe>.png` — Une image par classe
- `gradcam_toutes_classes.png` — Vue d'ensemble

---

### Étape 5 — Module climatique

Télécharger au préalable les données Météo-France (licence ouverte Etalab 2.0) dans `data/meteofrance/` :

```bash
mkdir -p data/meteofrance && cd data/meteofrance
B=https://meteofrance.s3.sbg.io.cloud.ovh.net/data/synchro_ftp/BASE/QUOT
for d in 80 51 28 49 33; do
  for k in RR-T-Vent autres-parametres; do
    curl -O "$B/Q_${d}_previous-1950-2024_${k}.csv.gz"
  done
done
cd ../..
```

Source : https://www.data.gouv.fr/fr/datasets/donnees-climatologiques-de-base-quotidiennes/

```bash
python src/climate_risk_model.py                # données Météo-France
python src/climate_risk_model.py --synthetique  # ancien générateur synthétique (comparaison)
```

Durée estimée : 2-5 min  
Génère dans `results/climate/` :
- `dataset_climatique.csv`
- `courbes_roc.png`
- `matrices_confusion.png`
- `importance_variables.png`
- `risque_temporel.png`
- `resultats_climate.json`

---

## Description des modules <a name="modules"></a>

### `data_preprocessing.py`

- Chargement et validation du dataset depuis `data/wheat_dataset/`
- Augmentation : rotation ±30°, flip H/V, luminosité/contraste (le `RandomCrop` déclaré est sans effet car appliqué après un redimensionnement à la même taille)
- Normalisation ImageNet (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- Gestion du déséquilibre de classes par poids inversement proportionnels
- Division stratifiée 70/15/15

### `train_centralized.py`

- MobileNetV2 pré-entraîné sur ImageNet
- Phase 1 : Tête de classification gelée (10 epochs, lr=1e-3)
- Phase 2 : Fine-tuning 3 dernières couches (10 epochs, lr=1e-4)
- Optimiseur AdamW + CosineAnnealingLR
- Sauvegarde du meilleur modèle par accuracy de validation

### `task.py` + `server_app.py`

- Simulation séquentielle du protocole FedAvg (McMahan et al., 2017), sans Ray
- **Même split train/val/test que la baseline centralisée** (70/15/15, stratifié, seed=42)
- Seul le jeu d'entraînement (699 images) est réparti entre 5 clients, en **partitions disjointes**
  - IID : chaque client reçoit une fraction égale de chaque classe (~140 images)
  - Non-IID : répartition de Dirichlet par classe (α = 0,5, Hsu et al., 2019)
- Poids de classes calculés localement par chaque client
- 10 rounds, 2 epochs locales, AdamW (lr = 1e-4), réseau entièrement entraînable
- Agrégation pondérée par le nombre d'exemples de chaque client
- Le **modèle global** est évalué à chaque round sur la validation commune ; le meilleur round est ensuite évalué une seule fois sur le test commun (150 images)

### `server_fedprox.py`

- FedProx (Li et al., 2020) : terme proximal (μ/2)·‖w − w_global‖² sur les paramètres entraînables, μ = 0,1
- Même graine et même partition Non-IID que FedAvg : seule la valeur de μ diffère
- Graphique comparatif FedAvg vs FedProx

### `client_app.py`

- Client Flower conservé pour un futur déploiement réel (Linux / multi-machines) ; non utilisé par la simulation séquentielle

### `explainability.py`

- Grad-CAM sur la dernière couche convolutive de MobileNetV2 (`features[-1][0]`)
- Une image par classe, tirée du **jeu de test**
- Superposition colorimétrique (jet colormap, 50/50) sur l'image originale

### `climate_risk_model.py`

- **Données réelles Météo-France** (base climatologique quotidienne), 2015-2024, une station de référence par département :
  Abbeville (80), Reims-Prunay (51), Chartres (28), Angers-Beaucouzé (49), Bordeaux-Mérignac (33) — 18 265 journées
- Variables : TN, TX, TM, RR, UM et DHUMI80 (durée d'humidité ≥ 80 %, proxy de mouillure foliaire)
- Lacunes : interpolation linéaire (≤ 3 jours) puis moyenne mensuelle de la station
- Jour favorable : humidité > 70 %, pluie > 1 mm, 8 °C ≤ T ≤ 25 °C, d'octobre à juin ; risque si au moins 2 jours favorables consécutifs
- **Cible de prévision** : risque dans les 3 jours suivants (J+1..J+3), à partir des données connues jusqu'au jour J
- Features (23) : météo du jour, moyennes glissantes 3 j et 7 j, état observé au jour J, jour de l'année, mois, station (one-hot)
- **Split temporel** : entraînement sur 2015-2022, test sur 2023-2024
- Baseline naïve « persistance » (risque à venir = risque du jour)
- Random Forest (300 arbres, profondeur 15, class_weight="balanced") + Gradient Boosting (300 estimateurs, profondeur 6)

---

## Résultats obtenus <a name="résultats"></a>

### Détection visuelle (jeu de test commun, 150 images)

| Configuration | Accuracy | F1-macro | Meilleur round |
|---------------|----------|----------|----------------|
| Centralisé (tête puis 3 derniers blocs) | 74,7 % | 0,743 | — |
| **Centralisé, réseau complet (même recette que le FL)** | **84,7 %** | **0,833** | epoch 15 / 20 |
| FedAvg IID | 82,7 % | 0,814 | 7 / 10 |
| FedAvg Non-IID (Dirichlet α = 0,5) | 76,7 % | 0,765 | 9 / 10 |
| FedProx μ = 0,1 Non-IID | 77,3 % | 0,763 | 8 / 10 |

- Intervalle de confiance à 95 % sur l'accuracy : environ ±6 à 7 points (test de 150 images).
- Coût de la fédération par rapport au centralisé équivalent : **2,0 points en IID**, **8,0 points en Non-IID**.
- La classe la plus touchée en Non-IID est YellowRust (F1 0,79 → 0,63) : 90 % de ses images d'entraînement sont chez un seul client.
- FedProx (μ = 0,1) n'apporte pas de gain significatif par rapport à FedAvg dans ce scénario.
- Grad-CAM : activations pertinentes pour la rouille brune, mais centrées sur l'épi (septoriose) et sur le sol (rouille jaune) — biais de contexte du dataset.

### Prédiction climatique (Météo-France, test sur 2023-2024, prévalence 22,4 %)

| Modèle | Précision | Rappel | F1 | AUC-ROC |
|--------|-----------|--------|----|---------|
| Baseline persistance | 0,756 | 0,482 | 0,588 | 0,718 |
| Random Forest | 0,581 | 0,611 | 0,596 | 0,845 |
| Gradient Boosting | 0,727 | 0,443 | 0,550 | 0,825 |

Les labels de risque sont issus d'une règle agronomique appliquée aux mesures, et non d'observations d'infections : le modèle prévoit des conditions favorables à la septoriose.

---

## Dépannage <a name="dépannage"></a>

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

**Dataset non trouvé**  
Vérifiez que les images sont bien dans `data/wheat_dataset/<Classe>/` et que les sous-dossiers contiennent au moins 10 images chacun.

---

## Références

- **Flower (flwr)** : [flower.dev](https://flower.dev)
- **MobileNetV2** : Sandler et al., *MobileNetV2: Inverted Residuals and Linear Bottlenecks*, CVPR 2018
- **FedAvg** : McMahan et al., *Communication-Efficient Learning of Deep Networks from Decentralized Data*, AISTATS 2017
- **FedProx** : Li et al., *Federated Optimization in Heterogeneous Networks*, MLSys 2020
- **Grad-CAM** : Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, ICCV 2017
- **Septoriose** : INRAE, *Zymoseptoria tritici — Épidémiologie et gestion*, 2022

---

*Prototype réalisé dans le cadre d'un mémoire M2 Data Science — Détection des maladies du blé tendre par Federated Learning*
