"""
server_app.py — Simulation du protocole FedAvg / FedProx (séquentielle, sans Ray)
==================================================================================
Ray (moteur de simulation de Flower) ne supporte pas bien Windows. Ce script
reproduit donc manuellement le protocole FedAvg (McMahan et al., 2017) :
  - À chaque round : envoi des poids globaux -> entraînement local -> agrégation
    pondérée par le nombre d'exemples -> évaluation du MODÈLE GLOBAL.

Protocole d'évaluation (identique à la baseline centralisée) :
  - Le dataset est divisé en train / val / test (70/15/15, stratifié, seed=42)
    avec EXACTEMENT le même split que train_centralized.py.
  - Seul le jeu d'entraînement (699 images) est réparti entre les clients,
    en partitions DISJOINTES (aucune image partagée entre deux clients).
  - Le modèle global agrégé est évalué à chaque round sur le jeu de validation
    commun, puis une seule fois sur le jeu de test commun (150 images) à la fin.
    -> Les résultats sont directement comparables à la baseline centralisée.

Partitionnement :
  - IID     : chaque client reçoit une fraction égale de chaque classe
  - Non-IID : répartition de Dirichlet (alpha=0.5) par classe — méthode standard
              de la littérature FL (Hsu et al., 2019) pour simuler des
              exploitations dont la prévalence des maladies diffère.

Exécution :
  python src\\server_app.py --mode iid
  python src\\server_app.py --mode non_iid
"""

import sys
import json
import argparse
import random
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Tuple
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent))

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, confusion_matrix

from data_preprocessing import (
    collect_image_paths, stratified_split,
    WheatDiseaseDataset, get_train_transforms, get_val_transforms,
    DATA_DIR, TRAIN_RATIO, VAL_RATIO
)
from task import build_model, get_weights, set_weights, train, test, DEVICE


# ─── Configuration ────────────────────────────────────────────────────────────

NUM_CLIENTS     = 5
NUM_ROUNDS      = 10
BATCH_SIZE      = 16
LOCAL_EPOCHS    = 2
LR_LOCAL        = 1e-4
DIRICHLET_ALPHA = 0.5
SEED            = 42
RESULTS_DIR     = Path("results/federated")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ─── Partitionnement du jeu d'entraînement ────────────────────────────────────

def partition_dataset(
    labels: List[int],
    num_clients: int,
    mode: str = "iid",
    alpha: float = DIRICHLET_ALPHA,
    min_size: int = 10,
    seed: int = SEED
) -> List[List[int]]:
    """
    Répartit les indices du jeu d'entraînement entre les clients.
    Les partitions sont DISJOINTES et couvrent tout le jeu d'entraînement.
    Retourne une liste (une par client) de listes d'indices.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    classes = np.unique(labels)

    if mode == "iid":
        client_idx = [[] for _ in range(num_clients)]
        for c in classes:
            idx = rng.permutation(np.where(labels == c)[0])
            for k, chunk in enumerate(np.array_split(idx, num_clients)):
                client_idx[k].extend(chunk.tolist())
        return client_idx

    if mode == "non_iid":
        # Tirage de Dirichlet : pour chaque classe, la proportion d'images
        # attribuée à chaque client suit Dir(alpha). alpha petit -> forte
        # hétérogénéité. On re-tire si un client a moins de `min_size` images.
        for _ in range(1000):
            client_idx = [[] for _ in range(num_clients)]
            for c in classes:
                idx = rng.permutation(np.where(labels == c)[0])
                props = rng.dirichlet(np.repeat(alpha, num_clients))
                cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
                for k, chunk in enumerate(np.split(idx, cuts)):
                    client_idx[k].extend(chunk.tolist())
            if min(len(ci) for ci in client_idx) >= min_size:
                return client_idx
        raise RuntimeError("Impossible de trouver une partition Dirichlet valide")

    raise ValueError(f"Mode inconnu : {mode}")


def local_class_weights(local_labels: List[int], num_classes: int) -> torch.Tensor:
    """
    Poids de classes calculés LOCALEMENT par chaque client (le client ne connaît
    pas la distribution globale — respect du principe du FL). Les classes absentes
    localement reçoivent un poids neutre (sans effet puisqu'elles n'apparaissent pas).
    """
    counts = Counter(local_labels)
    total = len(local_labels)
    present = len(counts)
    w = [total / (present * counts[c]) if counts.get(c) else 1.0
         for c in range(num_classes)]
    return torch.tensor(w, dtype=torch.float32)


# ─── Agrégation FedAvg ────────────────────────────────────────────────────────

def fedavg_aggregate(
    global_weights: List[np.ndarray],
    client_updates: List[Tuple[List[np.ndarray], int]]
) -> List[np.ndarray]:
    """
    Agrégation FedAvg : moyenne des poids pondérée par le nombre d'exemples.
    Le calcul est fait en float64 puis reconverti dans le type d'origine
    (ex. num_batches_tracked de BatchNorm est en int64).
    """
    total_examples = sum(n for _, n in client_updates)
    aggregated = [np.zeros_like(w, dtype=np.float64) for w in global_weights]

    for client_weights, n_examples in client_updates:
        coef = n_examples / total_examples
        for i, cw in enumerate(client_weights):
            aggregated[i] += coef * cw.astype(np.float64)

    return [a.astype(g.dtype) for a, g in zip(aggregated, global_weights)]


# ─── Évaluation détaillée du modèle global ────────────────────────────────────

@torch.no_grad()
def predict_all(model, loader):
    model.eval()
    preds, trues = [], []
    for images, labels in loader:
        out = model(images.to(DEVICE))
        preds.extend(out.argmax(1).cpu().numpy().tolist())
        trues.extend(labels.numpy().tolist())
    return np.array(trues), np.array(preds)


# ─── Boucle de simulation FL ──────────────────────────────────────────────────

def run_fedavg_simulation(mode: str = "iid", proximal_mu: float = 0.0):
    """
    Simule le Federated Learning de manière séquentielle.
    Implémente FedAvg (mu=0) ou FedProx (mu>0).
    """
    set_seed(SEED)
    strategy_name = "FedAvg" if proximal_mu == 0.0 else f"FedProx_mu{proximal_mu}"

    print("=" * 60)
    print(f"SIMULATION FL — {strategy_name} | Mode : {mode.upper()}")
    print(f"Clients : {NUM_CLIENTS} | Rounds : {NUM_ROUNDS} | Epochs locales : {LOCAL_EPOCHS}")
    print("=" * 60)

    # 1. Même split train/val/test que la baseline centralisée
    image_paths, labels, class_names = collect_image_paths(DATA_DIR)
    num_classes = len(class_names)
    X_train, y_train, X_val, y_val, X_test, y_test = stratified_split(
        image_paths, labels, train_ratio=TRAIN_RATIO, val_ratio=VAL_RATIO, seed=SEED
    )
    print(f"\nSplit commun : train={len(X_train)} | val={len(X_val)} | test={len(X_test)}")

    # 2. Partition du train entre clients (disjointe)
    parts = partition_dataset(y_train, NUM_CLIENTS, mode)
    assert sum(len(p) for p in parts) == len(X_train)
    assert len(set().union(*map(set, parts))) == len(X_train), "partitions non disjointes"

    print(f"\nPartitionnement {mode.upper()} (disjoint) :")
    client_data, client_dist = [], []
    for cid, idx in enumerate(parts):
        c_paths  = [X_train[i] for i in idx]
        c_labels = [y_train[i] for i in idx]
        dist = [int(Counter(c_labels).get(c, 0)) for c in range(num_classes)]
        client_dist.append(dist)
        print(f"  Client {cid} : {len(idx):4d} images | par classe {dist}")
        loader = DataLoader(
            WheatDiseaseDataset(c_paths, c_labels, get_train_transforms()),
            batch_size=BATCH_SIZE, shuffle=True, num_workers=0
        )
        client_data.append((loader, local_class_weights(c_labels, num_classes)))

    val_loader = DataLoader(WheatDiseaseDataset(X_val, y_val, get_val_transforms()),
                            batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(WheatDiseaseDataset(X_test, y_test, get_val_transforms()),
                             batch_size=32, shuffle=False, num_workers=0)

    # 3. Modèle global + modèle de travail réutilisé pour chaque client
    global_model   = build_model(num_classes)
    global_weights = get_weights(global_model)
    client_model   = build_model(num_classes)

    history = {"rounds": [], "val_loss": [], "val_acc": [], "val_f1_macro": [],
               "train_loss": [], "train_acc": []}
    best_val_acc, best_weights, best_round = -1.0, None, 0

    t_start = time.time()
    for rnd in range(1, NUM_ROUNDS + 1):
        print(f"\n[Round {rnd:02d}/{NUM_ROUNDS}]")
        updates, tr_losses, tr_accs, n_list = [], [], [], []

        # ── FIT : entraînement local de chaque client ──
        for cid, (loader, cw) in enumerate(client_data):
            set_weights(client_model, global_weights)
            m = train(client_model, loader, epochs=LOCAL_EPOCHS, lr=LR_LOCAL,
                      class_weights=cw, proximal_mu=proximal_mu,
                      global_params=global_weights if proximal_mu > 0 else None)
            n = len(loader.dataset)
            updates.append((get_weights(client_model), n))
            tr_losses.append(m["train_loss"]); tr_accs.append(m["train_acc"]); n_list.append(n)
            print(f"  Client {cid} | n={n:3d} | Train loss={m['train_loss']:.4f} acc={m['train_acc']:.4f}")

        # ── Agrégation ──
        global_weights = fedavg_aggregate(global_weights, updates)
        set_weights(global_model, global_weights)

        # ── Évaluation du MODÈLE GLOBAL sur la validation commune ──
        v = test(global_model, val_loader)
        yv, pv = predict_all(global_model, val_loader)
        f1v = f1_score(yv, pv, average="macro")
        w = np.array(n_list) / sum(n_list)

        history["rounds"].append(rnd)
        history["val_loss"].append(float(v["val_loss"]))
        history["val_acc"].append(float(v["val_acc"]))
        history["val_f1_macro"].append(float(f1v))
        history["train_loss"].append(float(np.dot(w, tr_losses)))
        history["train_acc"].append(float(np.dot(w, tr_accs)))

        if v["val_acc"] > best_val_acc:
            best_val_acc, best_round = v["val_acc"], rnd
            best_weights = [x.copy() for x in global_weights]

        print(f"  >> Modèle global | Val loss={v['val_loss']:.4f} "
              f"acc={v['val_acc']:.4f} F1={f1v:.4f} | {time.time()-t_start:.0f}s")

    # 4. Évaluation finale sur le TEST commun (meilleur round selon la validation)
    set_weights(global_model, best_weights)
    yt, pt = predict_all(global_model, test_loader)
    test_acc = float((yt == pt).mean())
    f1_macro = float(f1_score(yt, pt, average="macro"))
    f1_cls   = f1_score(yt, pt, average=None, labels=list(range(num_classes)))
    cm       = confusion_matrix(yt, pt, labels=list(range(num_classes)))

    print(f"\nMeilleur round (validation) : {best_round}")
    print(f"TEST — accuracy={test_acc:.4f} | F1-macro={f1_macro:.4f}")

    model_path = RESULTS_DIR / f"global_model_{strategy_name}_{mode}.pth"
    torch.save(global_model.state_dict(), model_path)

    final = {
        "strategy": strategy_name, "mode": mode,
        "num_clients": NUM_CLIENTS, "num_rounds": NUM_ROUNDS,
        "local_epochs": LOCAL_EPOCHS, "lr_local": LR_LOCAL,
        "proximal_mu": proximal_mu,
        "dirichlet_alpha": DIRICHLET_ALPHA if mode == "non_iid" else None,
        "client_class_distribution": client_dist,
        "class_names": class_names,
        "best_round": best_round,
        "test_accuracy": test_acc,
        "test_f1_macro": f1_macro,
        "test_f1_per_class": {class_names[i]: float(f1_cls[i]) for i in range(num_classes)},
        "test_confusion_matrix": cm.tolist(),
        "duration_s": round(time.time() - t_start, 1),
        "history": history,
    }
    return final


# ─── Visualisation et sauvegarde ──────────────────────────────────────────────

def plot_convergence(res: dict):
    h, mode, strategy = res["history"], res["mode"], res["strategy"]
    r = h["rounds"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(r, h["val_loss"], marker="o", color="#e74c3c", lw=2, label="Val loss (modèle global)")
    axes[0].plot(r, h["train_loss"], marker="s", color="#e74c3c", lw=2, ls="--", alpha=.6,
                 label="Train loss (moyenne clients)")
    axes[0].set(title=f"Loss — {strategy} ({mode.upper()})", xlabel="Round FL", ylabel="Loss")

    axes[1].plot(r, h["val_acc"], marker="o", color="#3498db", lw=2, label="Val accuracy (modèle global)")
    axes[1].plot(r, h["val_f1_macro"], marker="^", color="#2ecc71", lw=2, label="Val F1-macro (modèle global)")
    axes[1].plot(r, h["train_acc"], marker="s", color="#3498db", lw=2, ls="--", alpha=.6,
                 label="Train accuracy (moyenne clients)")
    axes[1].set(title=f"Accuracy — {strategy} ({mode.upper()})", xlabel="Round FL", ylabel="Score")

    for ax in axes:
        ax.legend(); ax.grid(alpha=.3); ax.set_xticks(r)
    plt.suptitle(f"Convergence FL — {strategy}, {mode.upper()}, {NUM_CLIENTS} clients, "
                 f"{LOCAL_EPOCHS} epochs locales | Test acc={res['test_accuracy']:.3f}")
    plt.tight_layout()
    path = RESULTS_DIR / f"convergence_{strategy.lower()}_{mode}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"Courbe sauvegardée : {path}")


def save_metrics_json(res: dict):
    path = RESULTS_DIR / f"metrics_{res['strategy'].lower()}_{res['mode']}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"Métriques sauvegardées : {path}")


# ─── Point d'entrée ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simulation FL FedAvg (sans Ray)")
    parser.add_argument("--mode", default="iid", choices=["iid", "non_iid"])
    parser.add_argument("--rounds", type=int, default=NUM_ROUNDS)
    args = parser.parse_args()
    NUM_ROUNDS = args.rounds

    res = run_fedavg_simulation(mode=args.mode, proximal_mu=0.0)
    plot_convergence(res)
    save_metrics_json(res)

    print("\n" + "=" * 60)
    print("SIMULATION TERMINÉE")
    print(f"  Test accuracy : {res['test_accuracy']:.4f}")
    print(f"  Test F1-macro : {res['test_f1_macro']:.4f}")
    print("=" * 60)
