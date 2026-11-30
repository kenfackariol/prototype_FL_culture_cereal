"""
server_fedprox.py — Simulation FedProx + comparaison avec FedAvg (sans Ray)
=============================================================================
FedProx (Li et al., 2020) ajoute au loss local un terme proximal
(mu/2)·||w - w_global||² qui limite la dérive des modèles locaux — utile
quand les données sont hétérogènes entre clients (Non-IID).

Les deux stratégies utilisent la même graine, le même split et la même
partition Dirichlet : seule la valeur de mu diffère.

Exécution :
  python src\\server_app.py --mode non_iid   # FedAvg
  python src\\server_fedprox.py              # FedProx + comparaison
"""

import sys
import json
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import server_app
from server_app import run_fedavg_simulation, plot_convergence, save_metrics_json, RESULTS_DIR

PROXIMAL_MU = 0.1


def compare_strategies(mode: str = "non_iid"):
    """Graphique comparatif FedAvg vs FedProx (modèle global, validation commune)."""
    fa_path = RESULTS_DIR / f"metrics_fedavg_{mode}.json"
    fp_path = RESULTS_DIR / f"metrics_fedprox_mu{PROXIMAL_MU}_{mode}.json"
    if not fa_path.exists():
        print(f"[!] Métriques FedAvg introuvables : {fa_path}")
        print("    Lancez d'abord : python src\\server_app.py --mode non_iid")
        return
    fa = json.load(open(fa_path, encoding="utf-8"))
    fp = json.load(open(fp_path, encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for res, lab, color, ls, mk in [(fa, "FedAvg", "#e74c3c", "-", "o"),
                                    (fp, f"FedProx (mu={PROXIMAL_MU})", "#3498db", "--", "s")]:
        h = res["history"]
        axes[0].plot(h["rounds"], h["val_loss"], label=lab, color=color, ls=ls, marker=mk, lw=2)
        axes[1].plot(h["rounds"], h["val_acc"],
                     label=f"{lab} — test acc={res['test_accuracy']:.3f}",
                     color=color, ls=ls, marker=mk, lw=2)
    axes[0].set(title="Loss validation (modèle global) — Non-IID", xlabel="Round FL", ylabel="Loss")
    axes[1].set(title="Accuracy validation (modèle global) — Non-IID", xlabel="Round FL", ylabel="Accuracy")
    for ax in axes:
        ax.legend(fontsize=11); ax.grid(alpha=.3); ax.set_xticks(fa["history"]["rounds"])
    plt.suptitle(f"FedAvg vs FedProx (mu={PROXIMAL_MU}) — Non-IID Dirichlet(α={fa['dirichlet_alpha']}), "
                 f"{fa['num_clients']} clients, {fa['local_epochs']} epochs locales", fontsize=13)
    plt.tight_layout()
    path = RESULTS_DIR / f"comparaison_fedavg_fedprox_{mode}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"\nGraphique comparatif sauvegardé : {path}")

    print("\nRésumé (jeu de test commun, 150 images) :")
    for res in (fa, fp):
        print(f"  {res['strategy']:16s} acc={res['test_accuracy']:.4f} | "
              f"F1-macro={res['test_f1_macro']:.4f} | meilleur round={res['best_round']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=server_app.NUM_ROUNDS)
    parser.add_argument("--mu", type=float, default=PROXIMAL_MU)
    args = parser.parse_args()
    server_app.NUM_ROUNDS = args.rounds
    PROXIMAL_MU = args.mu

    res = run_fedavg_simulation(mode="non_iid", proximal_mu=PROXIMAL_MU)
    plot_convergence(res)
    save_metrics_json(res)
    compare_strategies(mode="non_iid")
