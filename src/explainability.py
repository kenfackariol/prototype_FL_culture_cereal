"""
explainability.py — Visualisation Grad-CAM pour MobileNetV2
=============================================================
Ce script :
  - Charge le modèle centralisé pré-entraîné
  - Sélectionne 5 images de test (une par classe)
  - Génère les heatmaps Grad-CAM
  - Superpose les heatmaps sur les images originales
  - Sauvegarde les visualisations dans results/explainability/

Exécution :
  python src/explainability.py

Prérequis :
  Exécuter train_centralized.py en premier (le modèle doit être sauvegardé)

Dépendances :
  pip install torch torchvision grad-cam albumentations pillow matplotlib numpy
  Note : grad-cam est le nom du paquet pour pytorch-grad-cam
"""

import sys
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).parent))

import torch
from PIL import Image
from torchvision import models
import torch.nn as nn

# pytorch-grad-cam
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

import albumentations as A
from albumentations.pytorch import ToTensorV2

from data_preprocessing import (
    collect_image_paths, get_val_transforms,
    IMAGENET_MEAN, IMAGENET_STD, DATA_DIR
)


# ─── Configuration ────────────────────────────────────────────────────────────

DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH      = Path("results/centralized/best_model.pth")
METADATA_PATH   = Path("results/centralized/dataset_metadata.json")
RESULTS_DIR     = Path("results/explainability")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 224


# ─── Chargement du modèle ─────────────────────────────────────────────────────

def load_trained_model(num_classes: int) -> nn.Module:
    """Charge le modèle MobileNetV2 fine-tuné avec les poids sauvegardés."""
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes)
    )

    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()
    print(f" Modèle chargé depuis : {MODEL_PATH}")
    return model


# ─── Sélection d'une image par classe ─────────────────────────────────────────

def select_one_per_class(
    image_paths: List[str], labels: List[int], num_classes: int
) -> List[tuple]:
    """
    Sélectionne une image représentative par classe.
    Retourne une liste de (chemin, label).
    """
    selected = {}
    for path, label in zip(image_paths, labels):
        if label not in selected:
            selected[label] = path
        if len(selected) == num_classes:
            break
    return [(selected[i], i) for i in range(num_classes) if i in selected]


# ─── Prétraitement d'une image pour le modèle ─────────────────────────────────

def preprocess_image(image_path: str) -> tuple:
    """
    Retourne :
      - tensor     : image normalisée prête pour le modèle (1, C, H, W)
      - img_rgb    : image RGB originale normalisée dans [0, 1] (pour la superposition)
    """
    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype=np.float32) / 255.0  # [0, 1]

    transform = get_val_transforms()
    augmented = transform(image=(img_array * 255).astype(np.uint8))
    tensor    = augmented["image"].unsqueeze(0).to(DEVICE)

    return tensor, img_array


# ─── Génération Grad-CAM ─────────────────────────────────────────────────────

def generate_gradcam(
    model: nn.Module,
    tensor: torch.Tensor,
    img_rgb: np.ndarray,
    target_class: int
) -> np.ndarray:
    """
    Génère la heatmap Grad-CAM et la superpose sur l'image originale.

    La dernière couche convolutive de MobileNetV2 est features[18][0].
    """
    # Identification de la couche cible (dernière couche convolutive)
    target_layer = [model.features[-1][0]]

    with GradCAM(model=model, target_layers=target_layer) as cam:
        targets = [ClassifierOutputTarget(target_class)]
        grayscale_cam = cam(input_tensor=tensor, targets=targets)
        grayscale_cam = grayscale_cam[0]  # (H, W)

    # Superposition de la heatmap sur l'image originale
    visualization = show_cam_on_image(img_rgb, grayscale_cam, use_rgb=True)
    return visualization, grayscale_cam


# ─── Visualisation complète ───────────────────────────────────────────────────

def create_gradcam_figure(
    model: nn.Module,
    samples: List[tuple],
    class_names: List[str]
):
    """
    Génère un figure avec pour chaque classe :
      - Image originale
      - Heatmap Grad-CAM seule
      - Superposition
    Et sauvegarde les résultats.
    """
    n = len(samples)
    fig, axes = plt.subplots(n, 3, figsize=(15, 4 * n))

    if n == 1:
        axes = [axes]

    fig.suptitle(
        "Explicabilité Grad-CAM — MobileNetV2\n"
        "Colonne 1 : Image originale | Colonne 2 : Heatmap | Colonne 3 : Superposition",
        fontsize=13, y=1.01
    )

    for row, (img_path, label) in enumerate(samples):
        class_name = class_names[label]
        tensor, img_rgb = preprocess_image(img_path)

        # Prédiction du modèle
        with torch.no_grad():
            output = model(tensor)
            probs  = torch.softmax(output, dim=1)[0]
            pred   = output.argmax(dim=1).item()
            conf   = probs[pred].item()

        pred_name = class_names[pred]
        correct   = "- " if pred == label else "❌"

        # Génération Grad-CAM
        visualization, heatmap = generate_gradcam(model, tensor, img_rgb, label)

        # ── Colonne 1 : Image originale ──
        axes[row][0].imshow(img_rgb)
        axes[row][0].set_title(f"Classe réelle : {class_name}", fontsize=10)
        axes[row][0].axis("off")

        # ── Colonne 2 : Heatmap ──
        axes[row][1].imshow(heatmap, cmap="jet")
        axes[row][1].set_title("Heatmap Grad-CAM", fontsize=10)
        axes[row][1].axis("off")
        plt.colorbar(
            plt.cm.ScalarMappable(cmap="jet"),
            ax=axes[row][1], fraction=0.046, pad=0.04
        )

        # ── Colonne 3 : Superposition ──
        axes[row][2].imshow(visualization)
        axes[row][2].set_title(
            f"Prédiction : {pred_name} ({conf:.1%}) {correct}",
            fontsize=10,
            color="green" if pred == label else "red"
        )
        axes[row][2].axis("off")

        # Sauvegarde individuelle
        individual_path = RESULTS_DIR / f"gradcam_{class_name.replace(' ', '_')}.png"
        fig_indiv, ax_indiv = plt.subplots(1, 3, figsize=(12, 4))
        ax_indiv[0].imshow(img_rgb);     ax_indiv[0].set_title("Original");    ax_indiv[0].axis("off")
        ax_indiv[1].imshow(heatmap, cmap="jet"); ax_indiv[1].set_title("Heatmap"); ax_indiv[1].axis("off")
        ax_indiv[2].imshow(visualization);        ax_indiv[2].set_title("Superposition"); ax_indiv[2].axis("off")
        fig_indiv.suptitle(f"Grad-CAM — {class_name} | Prédiction : {pred_name} {correct}")
        plt.tight_layout()
        fig_indiv.savefig(individual_path, dpi=150, bbox_inches="tight")
        plt.close(fig_indiv)
        print(f"   {class_name:20s} → prédiction : {pred_name} ({conf:.1%}) | sauvegardé : {individual_path.name}")

    plt.tight_layout()
    all_path = RESULTS_DIR / "gradcam_toutes_classes.png"
    fig.savefig(all_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Figure complète sauvegardée : {all_path}")


# ─── Point d'entrée ───────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("EXPLICABILITÉ GRAD-CAM — MobileNetV2")
    print("=" * 60)

    # 1. Chargement des métadonnées
    if not METADATA_PATH.exists():
        print(f"  Métadonnées non trouvées : {METADATA_PATH}")
        print("   Exécutez d'abord : python src/train_centralized.py")
        return

    with open(METADATA_PATH) as f:
        metadata = json.load(f)

    class_names = metadata["class_names"]
    num_classes = metadata["num_classes"]
    print(f"Classes ({num_classes}) : {class_names}")

    # 2. Vérification du modèle
    if not MODEL_PATH.exists():
        print(f"  Modèle non trouvé : {MODEL_PATH}")
        print("   Exécutez d'abord : python src/train_centralized.py")
        return

    # 3. Chargement du modèle
    model = load_trained_model(num_classes)

    # 4. Sélection d'une image par classe, prise dans le JEU DE TEST
    #    (images jamais vues pendant l'entraînement)
    from data_preprocessing import stratified_split
    image_paths, labels, _ = collect_image_paths(DATA_DIR)
    _, _, _, _, X_test, y_test = stratified_split(image_paths, labels)
    samples = select_one_per_class(X_test, y_test, num_classes)
    print(f"\n{len(samples)} images du jeu de test sélectionnées (une par classe)")

    # 5. Génération des visualisations Grad-CAM
    print("\nGénération des heatmaps Grad-CAM :")
    create_gradcam_figure(model, samples, class_names)

    print(f"\n Visualisations Grad-CAM sauvegardées dans : {RESULTS_DIR}")


if __name__ == "__main__":
    # --model <chemin.pth> pour expliquer un autre modèle (ex. centralisé réseau complet)
    if "--model" in sys.argv:
        MODEL_PATH = Path(sys.argv[sys.argv.index("--model") + 1])
        RESULTS_DIR = Path("results/explainability") / MODEL_PATH.parent.name
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    main()
