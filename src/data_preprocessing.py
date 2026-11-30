"""
data_preprocessing.py — Prétraitement du dataset de maladies du blé
====================================================================
Dataset utilisé : "Wheat Disease Dataset Small" (yasserhessein/wheat-disease-dataset-small)
Classes : Yellow Rust, Brown Rust, Septoria, Mildew, Healthy (5 classes)

Téléchargement manuel (si API Kaggle non disponible) :
  1. Créer un compte sur https://www.kaggle.com
  2. Télécharger depuis : https://www.kaggle.com/datasets/yasserhessein/wheat-disease-dataset-small
  3. Décompresser dans data/wheat_dataset/

Exécution :
  python src/data_preprocessing.py

Dépendances :
  pip install albumentations torch torchvision scikit-learn numpy pillow
"""

import os
import json
import numpy as np
from pathlib import Path
from collections import Counter

import albumentations as A
from albumentations.pytorch import ToTensorV2

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder
from sklearn.model_selection import train_test_split
from PIL import Image


# ─── Configuration ────────────────────────────────────────────────────────────

DATA_DIR = Path("data/wheat_dataset")
RESULTS_DIR = Path("results/centralized")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224

# Statistiques ImageNet (normalisation standard)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Ratio de division du dataset
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15


# ─── Transformations Albumentations ───────────────────────────────────────────

def get_train_transforms() -> A.Compose:
    """Transformations d'augmentation pour l'entraînement."""
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.Rotate(limit=30, p=0.6),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.RandomCrop(height=IMG_SIZE, width=IMG_SIZE, p=0.3),
        A.Resize(IMG_SIZE, IMG_SIZE),  # s'assurer de la taille après crop
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


def get_val_transforms() -> A.Compose:
    """Transformations sans augmentation pour validation/test."""
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2(),
    ])


# ─── Dataset personnalisé ─────────────────────────────────────────────────────

class WheatDiseaseDataset(Dataset):
    """Dataset PyTorch pour les maladies du blé avec transformations Albumentations."""

    def __init__(self, image_paths: list, labels: list, transforms: A.Compose = None):
        self.image_paths = image_paths
        self.labels      = labels
        self.transforms  = transforms

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Chargement de l'image en RGB
        image = np.array(Image.open(self.image_paths[idx]).convert("RGB"))
        label = self.labels[idx]

        if self.transforms:
            augmented = self.transforms(image=image)
            image = augmented["image"]

        return image, label


# ─── Fonctions utilitaires ────────────────────────────────────────────────────

def collect_image_paths(data_dir: Path):
    """
    Parcourt le répertoire data_dir et collecte les chemins d'images et leurs labels.
    Structure attendue : data_dir/<classe>/<image.jpg>
    """
    supported_exts = {".jpg", ".jpeg", ".png", ".bmp"}
    image_paths, labels, class_names = [], [], []

    # Récupération des classes triées alphabétiquement
    subdirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
    class_names = [d.name for d in subdirs]
    class_to_idx = {cls: idx for idx, cls in enumerate(class_names)}

    print(f"Classes trouvées ({len(class_names)}) : {class_names}")

    for subdir in subdirs:
        cls_idx = class_to_idx[subdir.name]
        # Tri explicite : ordre déterministe -> même split pour centralisé et FL
        for img_path in sorted(subdir.iterdir()):
            if img_path.suffix.lower() in supported_exts:
                image_paths.append(str(img_path))
                labels.append(cls_idx)

    print(f"Total images collectées : {len(image_paths)}")
    return image_paths, labels, class_names


def compute_class_weights(labels: list, num_classes: int) -> torch.Tensor:
    """
    Calcule des poids inversement proportionnels à la fréquence de chaque classe.
    Utilisés dans CrossEntropyLoss pour gérer le déséquilibre de classes.
    """
    counts = Counter(labels)
    total  = len(labels)
    weights = []

    for cls_idx in range(num_classes):
        count = counts.get(cls_idx, 1)  # évite division par zéro
        weights.append(total / (num_classes * count))

    weight_tensor = torch.FloatTensor(weights)
    print("\nPoids par classe (CrossEntropyLoss) :")
    return weight_tensor


def stratified_split(image_paths, labels, train_ratio=0.70, val_ratio=0.15, seed=42):
    """Division stratifiée : train / val / test."""
    # Train vs (val + test)
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        image_paths, labels,
        test_size=(1 - train_ratio),
        stratify=labels,
        random_state=seed
    )
    # Val vs Test
    val_size_relative = val_ratio / (val_ratio + TEST_RATIO)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp,
        test_size=(1 - val_size_relative),
        stratify=y_tmp,
        random_state=seed
    )
    return X_train, y_train, X_val, y_val, X_test, y_test


def create_weighted_sampler(labels: list) -> WeightedRandomSampler:
    """Crée un sampler pondéré pour équilibrer les batches d'entraînement."""
    counts  = Counter(labels)
    weights = [1.0 / counts[lbl] for lbl in labels]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    return sampler


# ─── Fonction principale ──────────────────────────────────────────────────────

def prepare_datasets(data_dir: Path = DATA_DIR, batch_size: int = 32):
    """
    Pipeline complet de préparation des données.
    Retourne : loaders (train, val, test), class_names, class_weights
    """
    print("=" * 60)
    print("PRÉTRAITEMENT DES DONNÉES")
    print("=" * 60)

    # 1. Collecte des chemins d'images
    image_paths, labels, class_names = collect_image_paths(data_dir)
    num_classes = len(class_names)

    # 2. Calcul des poids de classes
    class_weights = compute_class_weights(labels, num_classes)
    counts = Counter(labels)
    for i, name in enumerate(class_names):
        print(f"  {name:20s} | {counts[i]:4d} images | poids = {class_weights[i]:.3f}")

    # 3. Division stratifiée
    X_train, y_train, X_val, y_val, X_test, y_test = stratified_split(
        image_paths, labels, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO
    )
    print(f"\nDivision du dataset :")
    print(f"  Train      : {len(X_train)} images ({TRAIN_RATIO*100:.0f}%)")
    print(f"  Validation : {len(X_val)} images ({VAL_RATIO*100:.0f}%)")
    print(f"  Test       : {len(X_test)} images ({TEST_RATIO*100:.0f}%)")

    # 4. Création des datasets PyTorch
    train_dataset = WheatDiseaseDataset(X_train, y_train, get_train_transforms())
    val_dataset   = WheatDiseaseDataset(X_val,   y_val,   get_val_transforms())
    test_dataset  = WheatDiseaseDataset(X_test,  y_test,  get_val_transforms())

    # 5. Sampler pondéré pour l'entraînement
    train_sampler = create_weighted_sampler(y_train)

    # 6. DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              sampler=train_sampler, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size,
                              shuffle=False, num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_dataset,  batch_size=batch_size,
                              shuffle=False, num_workers=2, pin_memory=True)

    print(f"\nDataLoaders créés (batch_size={batch_size})")

    # 7. Sauvegarde des métadonnées
    metadata = {
        "class_names": class_names,
        "num_classes": num_classes,
        "class_weights": class_weights.tolist(),
        "splits": {
            "train": len(X_train),
            "val": len(X_val),
            "test": len(X_test)
        }
    }
    metadata_path = RESULTS_DIR / "dataset_metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Métadonnées sauvegardées : {metadata_path}")

    return (train_loader, val_loader, test_loader), class_names, class_weights


# ─── Point d'entrée ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not DATA_DIR.exists() or not any(DATA_DIR.iterdir()):
        print(f"\n Dataset introuvable dans '{DATA_DIR}'")
        print("Instructions de téléchargement :")
        print("  1. Installer l'API Kaggle : pip install kaggle")
        print("  2. Configurer ~/.kaggle/kaggle.json avec vos identifiants")
        print("  3. Exécuter : kaggle datasets download -d yasserhessein/wheat-disease-dataset-small")
        print("  4. Décompresser dans data/wheat_dataset/")
        print("\nOu téléchargement manuel depuis :")
        print("  https://www.kaggle.com/datasets/yasserhessein/wheat-disease-dataset-small")
    else:
        loaders, class_names, class_weights = prepare_datasets()
        train_loader, val_loader, test_loader = loaders

        # Vérification rapide d'un batch
        images, labels = next(iter(train_loader))
        print(f"\n Vérification batch : images={images.shape}, labels={labels.shape}")
        print("Prétraitement terminé avec succès !")
