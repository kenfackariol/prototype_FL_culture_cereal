"""
task.py — Définition du modèle et des fonctions partagées pour le Federated Learning
======================================================================================
Ce module est partagé entre le client et le serveur Flower.
Il définit : le modèle, les fonctions get/set_weights, train() et test().

Dépendances :
  pip install torch torchvision flwr[simulation]
"""

import numpy as np
from typing import List
from collections import OrderedDict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models


# ─── Configuration ────────────────────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─── Modèle MobileNetV2 ───────────────────────────────────────────────────────

def build_model(num_classes: int) -> nn.Module:
    """
    Construit MobileNetV2 pré-entraîné avec tête de classification personnalisée.
    Même architecture que train_centralized.py pour cohérence FL/centralisé.
    """
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes)
    )

    return model.to(DEVICE)


# ─── Gestion des poids (requis par Flower) ────────────────────────────────────

def get_weights(model: nn.Module) -> List[np.ndarray]:
    """
    Extrait les paramètres du modèle sous forme de liste de tableaux NumPy.
    Utilisé par le client Flower pour envoyer les poids au serveur.
    """
    # .copy() indispensable : sur CPU, .numpy() partage la mémoire du tenseur ;
    # sans copie, les poids envoyés seraient modifiés par l'entraînement suivant.
    return [val.detach().cpu().numpy().copy() for val in model.state_dict().values()]


def set_weights(model: nn.Module, weights: List[np.ndarray]) -> None:
    """
    Injecte une liste de tableaux NumPy dans le modèle (mise à jour des poids).
    Utilisé par le client Flower pour recevoir les poids agrégés du serveur.
    """
    params_dict = zip(model.state_dict().keys(), weights)
    state_dict  = OrderedDict(
        {k: torch.tensor(v) for k, v in params_dict}
    )
    model.load_state_dict(state_dict, strict=True)


# ─── Entraînement local ───────────────────────────────────────────────────────

def train(
    model: nn.Module,
    train_loader: DataLoader,
    epochs: int,
    lr: float = 1e-4,
    class_weights: torch.Tensor = None,
    proximal_mu: float = 0.0,
    global_params: List[np.ndarray] = None
) -> dict:
    """
    Entraîne le modèle localement pendant `epochs` epochs.

    Paramètres :
      - proximal_mu   : coefficient de régularisation FedProx (0 = FedAvg classique)
      - global_params : paramètres du modèle global (nécessaires pour FedProx)

    Retourne un dictionnaire avec les métriques d'entraînement.
    """
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(DEVICE) if class_weights is not None else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    # Paramètres globaux pour FedProx.
    # IMPORTANT : le terme proximal doit porter sur model.parameters() (tenseurs
    # attachés au graphe de calcul). model.state_dict() renvoie des tenseurs
    # détachés -> gradient nul -> FedProx serait équivalent à FedAvg.
    # Les buffers BatchNorm (running_mean/var) ne sont pas des paramètres
    # entraînables et sont donc exclus du terme proximal.
    use_prox = proximal_mu > 0 and global_params is not None
    if use_prox:
        keys = list(model.state_dict().keys())
        global_by_key = {
            k: torch.as_tensor(np.asarray(gp), dtype=torch.float32, device=DEVICE)
            for k, gp in zip(keys, global_params)
        }
        prox_pairs = [
            (p, global_by_key[name])
            for name, p in model.named_parameters() if p.requires_grad
        ]

    model.train()
    total_loss, correct, total = 0.0, 0, 0

    for epoch in range(epochs):
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            ce_loss = criterion(outputs, labels)
            loss    = ce_loss

            # Terme proximal FedProx : (mu/2) * ||w - w_global||^2
            if use_prox:
                proximal_term = sum((p - g).pow(2).sum() for p, g in prox_pairs)
                loss = loss + (proximal_mu / 2) * proximal_term

            loss.backward()
            optimizer.step()

            # On reporte la cross-entropy seule pour que les courbes
            # FedAvg / FedProx soient comparables
            total_loss += ce_loss.item() * images.size(0)
            preds       = outputs.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += images.size(0)

    return {
        "train_loss": total_loss / max(total, 1),
        "train_acc":  correct / max(total, 1),
        "num_samples": total
    }


# ─── Évaluation locale ────────────────────────────────────────────────────────

@torch.no_grad()
def test(
    model: nn.Module,
    val_loader: DataLoader,
    class_weights: torch.Tensor = None
) -> dict:
    """
    Évalue le modèle sur val_loader.
    Retourne un dictionnaire avec loss, accuracy et nombre d'échantillons.
    """
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(DEVICE) if class_weights is not None else None
    )
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in val_loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        outputs     = model(images)
        loss        = criterion(outputs, labels)

        total_loss += loss.item() * images.size(0)
        preds       = outputs.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        total      += images.size(0)

    return {
        "val_loss": total_loss / max(total, 1),
        "val_acc":  correct / max(total, 1),
        "num_samples": total
    }
