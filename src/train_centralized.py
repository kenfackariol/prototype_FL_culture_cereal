"""
train_centralized.py — Entraînement centralisé (baseline) avec MobileNetV2
===========================================================================
Ce script implémente l'entraînement centralisé en deux phases :
  Phase 1 : Entraînement de la tête de classification (10 epochs, couches convolutives gelées)
  Phase 2 : Fine-tuning des 3 dernières couches convolutives (10 epochs supplémentaires)

Exécution :
  python src/train_centralized.py

Dépendances :
  pip install torch torchvision albumentations scikit-learn matplotlib seaborn
"""

import json
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torchvision import models
from sklearn.metrics import f1_score, confusion_matrix, classification_report

# Import du module de prétraitement local
import sys
sys.path.insert(0, str(Path(__file__).parent))
from data_preprocessing import prepare_datasets, DATA_DIR


# ─── Configuration ────────────────────────────────────────────────────────────

DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE  = 32
EPOCHS_HEAD = 10   # Phase 1 : tête seulement
EPOCHS_FT   = 10   # Phase 2 : fine-tuning
LR_HEAD     = 1e-3
LR_FT       = 1e-4
RESULTS_DIR = Path("results/centralized")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print(f"Dispositif utilisé : {DEVICE}")


# ─── Modèle MobileNetV2 ───────────────────────────────────────────────────────

def build_model(num_classes: int) -> nn.Module:
    """
    Charge MobileNetV2 pré-entraîné et ajoute une tête de classification personnalisée.
    """
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

    # Geler toutes les couches convolutives au départ
    for param in model.features.parameters():
        param.requires_grad = False

    # Remplacement de la tête de classification
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes)
    )

    return model.to(DEVICE)


def unfreeze_last_layers(model: nn.Module, n_layers: int = 3):
    """Dégèle les n dernières couches convolutives pour le fine-tuning."""
    features = list(model.features.children())
    layers_to_unfreeze = features[-n_layers:]
    for layer in layers_to_unfreeze:
        for param in layer.parameters():
            param.requires_grad = True
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Couches dégelées : {n_layers} dernières | Paramètres entraînables : {n_trainable:,}")


# ─── Boucles d'entraînement et d'évaluation ──────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion) -> tuple[float, float]:
    """Entraîne le modèle pour une epoch. Retourne (loss, accuracy)."""
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion) -> tuple[float, float]:
    """Évalue le modèle. Retourne (loss, accuracy)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs = model(images)
        loss    = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def predict_all(model, loader) -> tuple[np.ndarray, np.ndarray]:
    """Retourne toutes les prédictions et labels réels pour le jeu de test."""
    model.eval()
    all_preds, all_labels = [], []

    for images, labels in loader:
        images = images.to(DEVICE)
        outputs = model(images)
        preds   = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    return np.array(all_preds), np.array(all_labels)


# ─── Visualisations ───────────────────────────────────────────────────────────

def plot_training_curves(history: dict, phase: str):
    """Trace et sauvegarde les courbes de loss et d'accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Loss
    axes[0].plot(history["train_loss"], label="Train", marker="o")
    axes[0].plot(history["val_loss"],   label="Validation", marker="s")
    axes[0].set_title(f"Loss — {phase}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(history["train_acc"], label="Train", marker="o")
    axes[1].plot(history["val_acc"],   label="Validation", marker="s")
    axes[1].set_title(f"Accuracy — {phase}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = RESULTS_DIR / f"courbes_{phase.replace(' ', '_').lower()}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Courbes sauvegardées : {path}")


def plot_confusion_matrix(cm: np.ndarray, class_names: list):
    """Trace et sauvegarde la matrice de confusion."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Matrice de confusion — Jeu de test")
    plt.ylabel("Classe réelle")
    plt.xlabel("Classe prédite")
    plt.tight_layout()
    path = RESULTS_DIR / "matrice_confusion.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Matrice de confusion sauvegardée : {path}")


# ─── Pipeline d'entraînement ──────────────────────────────────────────────────

def run_training_phase(
    model, train_loader, val_loader, criterion,
    lr: float, num_epochs: int, phase_name: str
) -> dict:
    """
    Exécute une phase d'entraînement complète et retourne l'historique des métriques.
    """
    # Optimiser seulement les paramètres entraînables
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=1e-6)

    history    = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_model_path = RESULTS_DIR / "best_model.pth"

    print(f"\n{'─'*50}")
    print(f"Phase : {phase_name} ({num_epochs} epochs, lr={lr})")
    print(f"{'─'*50}")

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion)
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        # Sauvegarde du meilleur modèle
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_model_path)
            flag = "okay !"
        else:
            flag = "  "

        elapsed = time.time() - t0
        print(f"  Epoch {epoch:02d}/{num_epochs} {flag} | "
              f"Train Loss={train_loss:.4f} Acc={train_acc:.4f} | "
              f"Val Loss={val_loss:.4f} Acc={val_acc:.4f} | "
              f"LR={scheduler.get_last_lr()[0]:.2e} | {elapsed:.1f}s")

    print(f"\n  Meilleure accuracy validation : {best_val_acc:.4f}")
    print(f"  Meilleur modèle sauvegardé : {best_model_path}")

    plot_training_curves(history, phase_name)
    return history


# ─── Point d'entrée ───────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("ENTRAÎNEMENT CENTRALISÉ — MobileNetV2")
    print("=" * 60)

    # 1. Chargement des données
    loaders, class_names, class_weights = prepare_datasets(DATA_DIR, BATCH_SIZE)
    train_loader, val_loader, test_loader = loaders
    num_classes = len(class_names)

    # 2. Construction du modèle
    model = build_model(num_classes)
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nMobileNetV2 chargé : {n_params:,} paramètres total | {n_trainable:,} entraînables")

    # 3. Fonction de perte pondérée
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))

    # ── PHASE 1 : Tête de classification seulement ──
    history_phase1 = run_training_phase(
        model, train_loader, val_loader, criterion,
        lr=LR_HEAD, num_epochs=EPOCHS_HEAD,
        phase_name="Phase 1 — Tête de classification"
    )

    # ── PHASE 2 : Fine-tuning couches convolutives ──
    print(f"\nDégel des 3 dernières couches convolutives...")
    unfreeze_last_layers(model, n_layers=3)

    history_phase2 = run_training_phase(
        model, train_loader, val_loader, criterion,
        lr=LR_FT, num_epochs=EPOCHS_FT,
        phase_name="Phase 2 — Fine-tuning"
    )

    # 4. Chargement du meilleur modèle pour l'évaluation finale
    print("\n" + "=" * 60)
    print("ÉVALUATION FINALE SUR LE JEU DE TEST")
    print("=" * 60)
    best_model_path = RESULTS_DIR / "best_model.pth"
    model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))

    # 5. Métriques sur le test
    y_pred, y_true = predict_all(model, test_loader)
    test_acc = (y_pred == y_true).mean()

    print(f"\nAccuracy globale (test) : {test_acc:.4f}")
    print("\nRapport de classification :")
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)

    f1_per_class = f1_score(y_true, y_pred, average=None)
    f1_macro     = f1_score(y_true, y_pred, average="macro")
    cm           = confusion_matrix(y_true, y_pred)

    print(f"F1-score macro : {f1_macro:.4f}")

    # 6. Visualisations
    plot_confusion_matrix(cm, class_names)

    # 7. Sauvegarde des résultats JSON
    results = {
        "test_accuracy": float(test_acc),
        "f1_macro": float(f1_macro),
        "f1_per_class": {
            class_names[i]: float(f1_per_class[i])
            for i in range(num_classes)
        },
        "history_phase1": history_phase1,
        "history_phase2": history_phase2,
        "class_names": class_names
    }
    results_path = RESULTS_DIR / "metrics.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nRésultats sauvegardés : {results_path}")
    print("Entraînement centralisé terminé :)!")


def main_full():
    """
    Baseline centralisée « à budget égal » avec le Federated Learning :
    même recette d'entraînement que les clients FL (réseau entièrement entraînable,
    AdamW lr=1e-4, batch 16, cross-entropy pondérée, pas de sampler pondéré),
    20 epochs = 10 rounds x 2 epochs locales. Seule différence : les données
    sont centralisées. Permet d'isoler le coût de la fédération.
    """
    import random
    from torch.utils.data import DataLoader
    from data_preprocessing import (collect_image_paths, stratified_split,
                                    compute_class_weights, WheatDiseaseDataset,
                                    get_train_transforms, get_val_transforms)
    from task import build_model as build_fl_model

    global RESULTS_DIR
    RESULTS_DIR = Path("results/centralized_full")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    EPOCHS, LR, BS = 20, 1e-4, 16

    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    print("=" * 60)
    print("CENTRALISÉ — MÊME RECETTE QUE LE FL (réseau complet, 20 epochs)")
    print("=" * 60)

    paths, labels, class_names = collect_image_paths(DATA_DIR)
    num_classes = len(class_names)
    X_tr, y_tr, X_v, y_v, X_te, y_te = stratified_split(paths, labels)
    class_weights = compute_class_weights(y_tr, num_classes)

    train_loader = DataLoader(WheatDiseaseDataset(X_tr, y_tr, get_train_transforms()),
                              batch_size=BS, shuffle=True, num_workers=0)
    val_loader = DataLoader(WheatDiseaseDataset(X_v, y_v, get_val_transforms()),
                            batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(WheatDiseaseDataset(X_te, y_te, get_val_transforms()),
                             batch_size=32, shuffle=False, num_workers=0)

    model = build_fl_model(num_classes)          # architecture identique au FL
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val, best_epoch, best_path = -1.0, 0, RESULTS_DIR / "best_model.pth"
    t0 = time.time()
    for epoch in range(1, EPOCHS + 1):
        tl, ta = train_one_epoch(model, train_loader, optimizer, criterion)
        vl, va = evaluate(model, val_loader, criterion)
        for k, v in zip(history, (tl, ta, vl, va)):
            history[k].append(v)
        if va > best_val:
            best_val, best_epoch = va, epoch
            torch.save(model.state_dict(), best_path)
        print(f"  Epoch {epoch:02d}/{EPOCHS} | Train loss={tl:.4f} acc={ta:.4f} | "
              f"Val loss={vl:.4f} acc={va:.4f} | {time.time()-t0:.0f}s", flush=True)

    plot_training_curves(history, "Centralisé — réseau complet")
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    y_pred, y_true = predict_all(model, test_loader)
    test_acc = float((y_pred == y_true).mean())
    f1_cls = f1_score(y_true, y_pred, average=None)
    f1_macro = float(f1_score(y_true, y_pred, average="macro"))
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names)
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    print(f"Meilleure epoch (validation) : {best_epoch}")
    print(f"TEST — accuracy={test_acc:.4f} | F1-macro={f1_macro:.4f}")

    with open(RESULTS_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "recette": "réseau complet, AdamW lr=1e-4, batch 16, 20 epochs, CE pondérée",
            "best_epoch": best_epoch,
            "test_accuracy": test_acc, "f1_macro": f1_macro,
            "f1_per_class": {class_names[i]: float(f1_cls[i]) for i in range(num_classes)},
            "confusion_matrix": cm.tolist(),
            "duration_s": round(time.time() - t0, 1),
            "history": history, "class_names": class_names,
        }, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    import sys as _sys
    if "--full" in _sys.argv:
        main_full()
    else:
        main()
