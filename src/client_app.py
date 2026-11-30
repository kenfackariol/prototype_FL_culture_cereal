"""
client_app.py — Client Flower pour l'apprentissage fédéré
===========================================================
Chaque client FL :
  - Charge sa partition locale du dataset
  - Entraîne le modèle localement (2 epochs par round)
  - Renvoie les poids mis à jour et les métriques au serveur

Exécution : Ce fichier est utilisé par server_app.py via flwr.simulation
            Ne pas exécuter directement.

Dépendances :
  pip install torch torchvision flwr[simulation] albumentations
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from typing import Dict, List, Tuple
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import flwr as fl
from flwr.common import (
    NDArrays, Scalar, Config,
    Parameters, FitIns, FitRes, EvaluateIns, EvaluateRes,
    ndarrays_to_parameters, parameters_to_ndarrays
)

from task import build_model, get_weights, set_weights, train, test
from data_preprocessing import WheatDiseaseDataset, get_train_transforms, get_val_transforms


# ─── Partitionnement du dataset ───────────────────────────────────────────────

def create_client_partition(
    all_image_paths: List[str],
    all_labels: List[int],
    client_id: int,
    num_clients: int,
    mode: str = "iid"
) -> Tuple[List[str], List[int], List[str], List[int]]:
    """
    Crée la partition locale d'un client selon le mode choisi.

    Modes :
      - "iid"     : Distribution équilibrée entre toutes les classes
      - "non_iid" : Chaque client reçoit majoritairement 1-2 classes
                    (simulation d'exploitations agricoles régionales spécialisées)
    """
    import random
    from collections import defaultdict

    # Regrouper les indices par classe
    class_indices = defaultdict(list)
    for idx, label in enumerate(all_labels):
        class_indices[label].append(idx)

    num_classes = len(class_indices)
    selected_train = []
    selected_val   = []

    if mode == "iid":
        # ── Mode IID : chaque client reçoit une fraction égale de chaque classe ──
        for cls_idx, indices in class_indices.items():
            random.seed(client_id * 100 + cls_idx)
            random.shuffle(indices)
            per_client = len(indices) // num_clients
            start = client_id * per_client
            end   = start + per_client if client_id < num_clients - 1 else len(indices)
            chunk = indices[start:end]
            # 85% train, 15% val
            split = int(0.85 * len(chunk))
            selected_train.extend(chunk[:split])
            selected_val.extend(chunk[split:])

    elif mode == "non_iid":
        # ── Mode Non-IID : client specialisé sur 1-2 classes principales ──
        # Chaque client reçoit 70% de ses données depuis 1-2 classes "primaires"
        # et 30% répartis sur les autres classes (bruit réaliste)
        primary_classes = [client_id % num_classes, (client_id + 1) % num_classes]

        for cls_idx, indices in class_indices.items():
            random.seed(client_id * 100 + cls_idx)
            random.shuffle(indices)

            if cls_idx in primary_classes:
                # Classe principale : 70% des données de cette classe
                n = int(0.70 * len(indices) / num_clients * num_clients)
                n = max(n // num_clients, 1)
            else:
                # Classe secondaire : 10% des données
                n = max(len(indices) // (num_clients * 3), 1)

            chunk = indices[:n] if len(indices) >= n else indices
            split = int(0.85 * len(chunk))
            selected_train.extend(chunk[:split])
            selected_val.extend(chunk[split:])

    # Extraction des chemins et labels
    train_paths  = [all_image_paths[i] for i in selected_train]
    train_labels = [all_labels[i] for i in selected_train]
    val_paths    = [all_image_paths[i] for i in selected_val]
    val_labels   = [all_labels[i] for i in selected_val]

    return train_paths, train_labels, val_paths, val_labels


# ─── Client Flower ────────────────────────────────────────────────────────────

class WheatFlowerClient(fl.client.Client):
    """
    Client Flower pour la détection des maladies du blé.
    Chaque instance représente un client (exploitation agricole) différent.
    """

    def __init__(
        self,
        client_id: int,
        train_loader: DataLoader,
        val_loader: DataLoader,
        num_classes: int,
        class_weights: torch.Tensor,
        local_epochs: int = 2,
        proximal_mu: float = 0.0
    ):
        self.client_id     = client_id
        self.train_loader  = train_loader
        self.val_loader    = val_loader
        self.num_classes   = num_classes
        self.class_weights = class_weights
        self.local_epochs  = local_epochs
        self.proximal_mu   = proximal_mu

        # Construction du modèle local
        self.model = build_model(num_classes)

    def get_parameters(self, config: Config) -> Parameters:
        """Retourne les paramètres actuels du modèle local."""
        return ndarrays_to_parameters(get_weights(self.model))

    def fit(self, ins: FitIns) -> FitRes:
        """
        Reçoit les poids globaux, entraîne localement, renvoie les nouveaux poids.
        """
        # Injection des poids globaux
        global_params = parameters_to_ndarrays(ins.parameters)
        set_weights(self.model, global_params)

        # Entraînement local
        metrics = train(
            model=self.model,
            train_loader=self.train_loader,
            epochs=self.local_epochs,
            lr=1e-4,
            class_weights=self.class_weights,
            proximal_mu=self.proximal_mu,
            global_params=global_params if self.proximal_mu > 0 else None
        )

        num_samples = len(self.train_loader.dataset)

        return FitRes(
            status=fl.common.Status(code=fl.common.Code.OK, message="OK"),
            parameters=ndarrays_to_parameters(get_weights(self.model)),
            num_examples=num_samples,
            metrics={"train_loss": metrics["train_loss"], "train_acc": metrics["train_acc"]}
        )

    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        """
        Reçoit les poids globaux, évalue le modèle localement.
        """
        set_weights(self.model, parameters_to_ndarrays(ins.parameters))
        metrics = test(self.model, self.val_loader, self.class_weights)

        return EvaluateRes(
            status=fl.common.Status(code=fl.common.Code.OK, message="OK"),
            loss=float(metrics["val_loss"]),
            num_examples=metrics["num_samples"],
            metrics={"val_acc": metrics["val_acc"]}
        )


# ─── Fabrique de clients (appelée par server_app.py) ─────────────────────────

def make_client_fn(
    all_image_paths: List[str],
    all_labels: List[int],
    num_clients: int,
    num_classes: int,
    class_weights: torch.Tensor,
    mode: str = "iid",
    batch_size: int = 16,
    local_epochs: int = 2,
    proximal_mu: float = 0.0
):
    """
    Retourne une fonction client_fn compatible avec flwr.simulation.start_simulation().
    """
    def client_fn(cid: str) -> fl.client.Client:
        client_id = int(cid)

        train_paths, train_labels, val_paths, val_labels = create_client_partition(
            all_image_paths, all_labels, client_id, num_clients, mode
        )

        train_dataset = WheatDiseaseDataset(train_paths, train_labels, get_train_transforms())
        val_dataset   = WheatDiseaseDataset(val_paths,   val_labels,   get_val_transforms())

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=0)
        val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=0)

        return WheatFlowerClient(
            client_id=client_id,
            train_loader=train_loader,
            val_loader=val_loader,
            num_classes=num_classes,
            class_weights=class_weights,
            local_epochs=local_epochs,
            proximal_mu=proximal_mu
        )

    return client_fn
