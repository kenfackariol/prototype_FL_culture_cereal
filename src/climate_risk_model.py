"""
climate_risk_model.py — Module de prédiction du risque phytosanitaire
======================================================================
Ce script :
  - Génère un dataset climatique synthétique réaliste (3 ans, 5 zones françaises)
  - Définit une variable cible "risque_septoriose" basée sur des règles agronomiques
  - Entraîne Random Forest et Gradient Boosting
  - Affiche les métriques et l'importance des variables
  - Sauvegarde les résultats dans results/climate/

Exécution :
  python src/climate_risk_model.py

Dépendances :
  pip install scikit-learn pandas numpy matplotlib seaborn
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime, timedelta

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)
from sklearn.preprocessing import StandardScaler


# ─── Configuration ────────────────────────────────────────────────────────────

RESULTS_DIR = Path("results/climate")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Zones agricoles françaises productrices de blé tendre
ZONES = {
    "Somme":        {"lat": 49.9, "lon": 2.3,  "climat": "oceanique_nord"},
    "Marne":        {"lat": 49.0, "lon": 4.0,  "climat": "semi_continental"},
    "Eure-et-Loir": {"lat": 48.4, "lon": 1.5,  "climat": "oceanique_centre"},
    "Maine-et-Loire":{"lat": 47.5, "lon": -0.6, "climat": "oceanique_doux"},
    "Gironde":      {"lat": 44.8, "lon": -0.6,  "climat": "oceanique_sud"},
}

ANNEES    = 3      # Durée de simulation
START_DATE = datetime(2021, 1, 1)
HORIZON   = 3      # Prévision du risque à J+1..J+3
TEST_YEAR = 2023   # Split temporel : train = années antérieures, test = cette année


# ─── Génération du dataset climatique synthétique ─────────────────────────────

def generate_climate_data() -> pd.DataFrame:
    """
    Génère un dataset climatique journalier réaliste pour chaque zone.

    Variables climatiques :
      - temp_max    : Température maximale journalière (°C)
      - temp_min    : Température minimale journalière (°C)
      - precipitation : Cumul de précipitations 24h (mm)
      - humidite    : Humidité relative moyenne (%)

    Les valeurs sont générées avec :
      - Saisonnalité (cosinus sur l'année)
      - Variabilité aléatoire réaliste selon la zone climatique
      - Corrélations inter-variables cohérentes
    """
    records = []
    n_days  = ANNEES * 365

    for zone_name, zone_info in ZONES.items():
        climat = zone_info["climat"]

        # ── Paramètres climatiques selon la zone ──
        # Humidité de base relevée pour mieux simuler les conditions françaises réelles
        if climat == "oceanique_nord":
            temp_base, temp_amp = 11, 8;  precip_moy, precip_std = 3.5, 3.5; hum_moy = 83
        elif climat == "semi_continental":
            temp_base, temp_amp = 10, 10; precip_moy, precip_std = 2.8, 3.0; hum_moy = 79
        elif climat == "oceanique_centre":
            temp_base, temp_amp = 12, 9;  precip_moy, precip_std = 3.0, 3.2; hum_moy = 81
        elif climat == "oceanique_doux":
            temp_base, temp_amp = 13, 8;  precip_moy, precip_std = 3.2, 3.5; hum_moy = 82
        else:  # oceanique_sud
            temp_base, temp_amp = 15, 9;  precip_moy, precip_std = 2.5, 3.0; hum_moy = 76

        dates = [START_DATE + timedelta(days=d) for d in range(n_days)]

        for d, date in enumerate(dates):
            # ── Saisonnalité : minimum en janvier, maximum en juillet ──
            day_of_year = date.timetuple().tm_yday
            season = np.cos(2 * np.pi * (day_of_year - 200) / 365)  # Max en été

            # ── Température ──
            temp_max = temp_base + temp_amp * season + np.random.normal(0, 2.5)
            temp_min = temp_max - (6 + np.random.normal(0, 1.5))
            temp_min = min(temp_min, temp_max - 1)

            # ── Précipitations (plus fréquentes en automne/hiver/printemps) ──
            precip_seasonal = precip_moy * (1.4 - 0.5 * season)
            rain_event = np.random.random() < 0.45  # Prob. de pluie = 45%
            precipitation = (
                np.random.exponential(precip_seasonal) if rain_event else 0.0
            )
            precipitation = max(0, precipitation)

            # ── Humidité (corrélée négativement avec temp, positivement avec pluie) ──
            hum_base = hum_moy - 5 * season  # Plus humide en hiver (+5 points)
            humidity = hum_base + (precipitation * 3.0) + np.random.normal(0, 4)
            humidity = np.clip(humidity, 30, 100)

            records.append({
                "date":          date.strftime("%Y-%m-%d"),
                "zone":          zone_name,
                "jour_annee":    day_of_year,
                "mois":          date.month,
                "temp_max":      round(temp_max, 1),
                "temp_min":      round(temp_min, 1),
                "temp_moy":      round((temp_max + temp_min) / 2, 1),
                "precipitation": round(precipitation, 1),
                "humidite":      round(humidity, 1),
            })

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    print(f"Dataset généré : {len(df)} lignes ({ANNEES} ans × {len(ZONES)} zones)")
    return df


# ─── Variable cible : risque septoriose ───────────────────────────────────────

def compute_septoriose_risk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcule la variable cible binaire 'risque_septoriose' selon les règles agronomiques
    assouplies pour refléter la réalité épidémiologique française.

    Risque = 1 si, pendant au moins 2 jours consécutifs :
      - Humidité relative > 70%  (seuil abaissé : humidité fréquente en France)
      - Précipitations > 1 mm    (seuil abaissé : même légère pluie favorise la spore)
      - Température entre 8°C et 25°C (plage élargie : Z. tritici actif dès 8°C)

    ET la saison est favorable (octobre à juin = cycle du blé d'hiver)

    Inspiré des critères épidémiologiques de la septoriose (Zymoseptoria tritici).
    Sur les données synthétiques, la prévalence obtenue est d'environ 5 % des jours.
    """
    df = df.copy().sort_values(["zone", "date"]).reset_index(drop=True)

    # ── Saison favorable : blé d'hiver semé en octobre, récolté en juillet ──
    df["saison_ble"] = df["mois"].isin([10, 11, 12, 1, 2, 3, 4, 5, 6]).astype(int)

    # ── Condition journalière favorable (seuils assouplis et réalistes) ──
    df["condition_jour"] = (
        (df["humidite"] > 70) &          # 80% → 70% : plus réaliste pour la France
        (df["precipitation"] > 1.0) &    # 2mm → 1mm : légère pluie suffit
        (df["temp_moy"] >= 8) &          # 10°C → 8°C : Z. tritici actif tôt
        (df["temp_moy"] <= 25) &         # 22°C → 25°C : plage élargie
        (df["saison_ble"] == 1)          # Uniquement pendant la saison du blé
    ).astype(int)

    # ── Fenêtre glissante de 2 jours consécutifs par zone ──
    df["risque_septoriose"] = 0

    for zone in df["zone"].unique():
        mask   = df["zone"] == zone
        cond   = df.loc[mask, "condition_jour"].values
        risque = np.zeros(len(cond), dtype=int)

        consecutifs = 0
        for i in range(len(cond)):
            if cond[i] == 1:
                consecutifs += 1
                if consecutifs >= 2:
                    # Marquer les jours de la fenêtre comme à risque
                    risque[max(0, i-1):i+1] = 1
            else:
                consecutifs = 0

        df.loc[mask, "risque_septoriose"] = risque

    # ── Cible de PRÉVISION : risque dans les HORIZON jours suivants (J+1..J+H) ──
    # Les features n'utilisent que les données connues jusqu'au jour J.
    # Sans ce décalage, la cible serait une fonction déterministe des features
    # du jour même : le modèle ne ferait que réapprendre la règle (AUC ~1 trivial).
    df["risque_futur"] = 0
    for zone in df["zone"].unique():
        mask = df["zone"] == zone
        r = df.loc[mask, "risque_septoriose"]
        futur = pd.concat([r.shift(-k) for k in range(1, HORIZON + 1)], axis=1).max(axis=1)
        df.loc[mask, "risque_futur"] = futur.values
    # Les derniers jours de chaque zone n'ont pas d'horizon complet
    df = df.dropna(subset=["risque_futur"]).reset_index(drop=True)
    df["risque_futur"] = df["risque_futur"].astype(int)

    n_risque = df["risque_septoriose"].sum()
    pct = n_risque / len(df) * 100
    print(f"\nVariable cible 'risque_septoriose' :")
    print(f"  Jours à risque : {n_risque} ({pct:.1f}%)")
    print(f"  Jours sains    : {len(df) - n_risque} ({100-pct:.1f}%)")
    print(f"Cible de prévision 'risque dans les {HORIZON} prochains jours' : "
          f"{df['risque_futur'].mean()*100:.1f}% des jours")

    return df


# ─── Features d'entrée pour le ML ────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> tuple:
    """
    Construit les features et la variable cible pour les modèles ML.
    Ajoute des features climatiques supplémentaires (moyennes glissantes, etc.)
    """
    df = df.copy().sort_values(["zone", "date"])

    # ── Features de base ──
    feature_cols = [
        "temp_max", "temp_min", "temp_moy",
        "precipitation", "humidite",
        "jour_annee", "mois"
    ]

    # ── Features dérivées : moyennes glissantes sur 3 et 7 jours (par zone) ──
    for zone in df["zone"].unique():
        mask = df["zone"] == zone
        for col in ["precipitation", "humidite", "temp_moy"]:
            df.loc[mask, f"{col}_3j"] = (
                df.loc[mask, col].rolling(3, min_periods=1).mean().values
            )
            df.loc[mask, f"{col}_7j"] = (
                df.loc[mask, col].rolling(7, min_periods=1).mean().values
            )

    derived_cols = [c for c in df.columns if c.endswith("_3j") or c.endswith("_7j")]
    # État observé au jour J (connu au moment de la prévision, donc légitime)
    etat_cols = ["condition_jour", "risque_septoriose"]
    all_features = feature_cols + derived_cols + etat_cols

    # Encodage de la zone (one-hot)
    zone_dummies = pd.get_dummies(df["zone"], prefix="zone").astype(int)
    feature_df   = pd.concat([df[all_features], zone_dummies], axis=1)

    X = feature_df.values.astype(float)
    y = df["risque_futur"].values   # cible : risque à J+1..J+HORIZON

    feature_names = list(feature_df.columns)
    print(f"\nFeatures construites : {len(feature_names)}")
    return X, y, feature_names, df


# ─── Entraînement et évaluation ───────────────────────────────────────────────

def train_and_evaluate(X_train, X_test, y_train, y_test, feature_names):
    """
    Entraîne Random Forest et Gradient Boosting, évalue sur le jeu de test.
    Retourne un dictionnaire de résultats.
    """
    models_config = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=15,
            min_samples_leaf=3,
            class_weight="balanced",   # Compense le déséquilibre automatiquement
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            min_samples_leaf=5,
            subsample=0.8,             # Réduction du surapprentissage
            random_state=RANDOM_STATE
        )
    }

    results = {}

    for name, model in models_config.items():
        print(f"\n{'─'*50}")
        print(f"Entraînement : {name}")
        print(f"{'─'*50}")

        model.fit(X_train, y_train)

        y_pred  = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        precision = precision_score(y_test, y_pred, zero_division=0)
        recall    = recall_score(y_test, y_pred, zero_division=0)
        f1        = f1_score(y_test, y_pred, zero_division=0)
        auc_roc   = roc_auc_score(y_test, y_proba)

        print(f"  Précision : {precision:.4f}")
        print(f"  Recall    : {recall:.4f}")
        print(f"  F1-score  : {f1:.4f}")
        print(f"  AUC-ROC   : {auc_roc:.4f}")
        print(f"\nRapport de classification :")
        print(classification_report(y_test, y_pred,
              target_names=["Sain", "Risque Septoriose"]))

        # Importance des variables (top 10)
        importances    = model.feature_importances_
        sorted_indices = np.argsort(importances)[::-1][:10]
        top_features   = [(feature_names[i], importances[i]) for i in sorted_indices]

        print("Top 10 variables importantes :")
        for feat, imp in top_features:
            bar = "█" * int(imp * 50)
            print(f"  {feat:35s} {imp:.4f} {bar}")

        results[name] = {
            "model": model,
            "y_pred": y_pred,
            "y_proba": y_proba,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "auc_roc": auc_roc,
            "top_features": top_features
        }

    return results


# ─── Visualisations ───────────────────────────────────────────────────────────

def plot_all_results(results: dict, y_test: np.ndarray, df: pd.DataFrame):
    """Génère toutes les visualisations et les sauvegarde."""

    # ── 1. Courbes ROC ──
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {"Random Forest": "#e74c3c", "Gradient Boosting": "#3498db"}

    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={res['auc_roc']:.3f})",
                color=colors[name], linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Aléatoire")
    ax.set_title("Courbes ROC — Prédiction du risque septoriose")
    ax.set_xlabel("Taux de Faux Positifs")
    ax.set_ylabel("Taux de Vrais Positifs")
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "courbes_roc.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  Courbes ROC sauvegardées")

    # ── 2. Matrices de confusion ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, res["y_pred"])
        ConfusionMatrixDisplay(cm, display_labels=["Sain", "Risque"]).plot(ax=ax, cmap="Blues")
        ax.set_title(f"Matrice de confusion — {name}")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "matrices_confusion.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   Matrices de confusion sauvegardées")

    # ── 3. Importance des variables (top 15) ──
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, (name, res) in zip(axes, results.items()):
        features, importances = zip(*res["top_features"])
        colors_bar = ["#2ecc71" if "precipitation" in f or "humidite" in f
                      else "#3498db" for f in features]
        ax.barh(range(len(features)), importances, color=colors_bar)
        ax.set_yticks(range(len(features)))
        ax.set_yticklabels(features, fontsize=9)
        ax.invert_yaxis()
        ax.set_title(f"Importance des variables — {name}")
        ax.set_xlabel("Importance")
        ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "importance_variables.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   Importance des variables sauvegardée")

    # ── 4. Évolution temporelle du risque par zone ──
    fig, axes = plt.subplots(len(ZONES), 1, figsize=(14, 3 * len(ZONES)), sharex=True)
    for ax, zone in zip(axes, ZONES.keys()):
        zone_df = df[df["zone"] == zone].copy()
        zone_df = zone_df.sort_values("date").head(365)  # 1ère année

        ax.fill_between(zone_df["date"], zone_df["risque_septoriose"],
                        alpha=0.4, color="#e74c3c", label="Risque")
        ax.plot(zone_df["date"], zone_df["humidite"] / 100,
                alpha=0.6, color="#3498db", linewidth=0.8, label="Humidité (/100)")
        ax.set_ylabel(zone, fontsize=9, rotation=0, labelpad=80)
        ax.set_ylim(0, 1.1)
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(alpha=0.2)

    plt.suptitle("Risque septoriose et humidité — 1ère année (toutes zones)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "risque_temporel.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("   Évolution temporelle sauvegardée")


# ─── Point d'entrée ───────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("MODULE DE PRÉDICTION DU RISQUE PHYTOSANITAIRE")
    print("Modèle : Septoriose du blé tendre (Zymoseptoria tritici)")
    print("=" * 60)

    # 1. Génération des données climatiques
    print("\n[1/5] Génération du dataset climatique synthétique...")
    df = generate_climate_data()

    # 2. Calcul de la variable cible
    print("\n[2/5] Calcul du risque septoriose (règles agronomiques)...")
    df = compute_septoriose_risk(df)

    # 3. Construction des features
    print("\n[3/5] Construction des features ML...")
    X, y, feature_names, df = build_features(df)

    # 4. Split TEMPOREL : un split aléatoire mélangerait des jours voisins
    #    (moyennes glissantes qui se chevauchent) entre train et test -> fuite.
    is_test = (df["date"].dt.year == TEST_YEAR).values
    X_train, X_test = X[~is_test], X[is_test]
    y_train, y_test = y[~is_test], y[is_test]
    print(f"Train (< {TEST_YEAR}) : {len(X_train)} | Test ({TEST_YEAR}) : {len(X_test)} "
          f"| prévalence test : {y_test.mean()*100:.1f}%")

    # 5. Baseline naïve « persistance » : risque demain = risque aujourd'hui
    base_pred = df.loc[is_test, "risque_septoriose"].values
    baseline = {
        "precision": precision_score(y_test, base_pred, zero_division=0),
        "recall":    recall_score(y_test, base_pred, zero_division=0),
        "f1":        f1_score(y_test, base_pred, zero_division=0),
        "auc_roc":   roc_auc_score(y_test, base_pred),
    }
    print(f"\nBaseline persistance : F1={baseline['f1']:.4f} | AUC={baseline['auc_roc']:.4f}")

    # 6. Entraînement et évaluation
    print("\n[4/5] Entraînement des modèles...")
    results = train_and_evaluate(X_train, X_test, y_train, y_test, feature_names)

    # 6. Visualisations
    print("\n[5/5] Génération des visualisations...")
    plot_all_results(results, y_test, df)

    # 7. Sauvegarde des métriques JSON
    metrics_json = {
        "protocole": {
            "cible": f"risque septoriose dans les {HORIZON} jours suivants (J+1..J+{HORIZON})",
            "split": f"temporel — train < {TEST_YEAR}, test = {TEST_YEAR}",
            "donnees": "synthétiques (générateur saisonnier), cible issue d'une règle agronomique",
        },
        "prevalence_par_zone_pct": {
            z: float(df.loc[df["zone"] == z, "risque_futur"].mean() * 100) for z in ZONES
        },
        "Baseline persistance": {k: float(v) for k, v in baseline.items()},
    }
    for name, res in results.items():
        metrics_json[name] = {
            "precision": res["precision"],
            "recall":    res["recall"],
            "f1":        res["f1"],
            "auc_roc":   res["auc_roc"],
            "top_features": [(f, float(i)) for f, i in res["top_features"]]
        }

    # Statistiques du dataset climatique
    metrics_json["dataset_info"] = {
        "total_records": len(df),
        "annees": ANNEES,
        "zones": list(ZONES.keys()),
        "pct_risque": float(df["risque_septoriose"].mean() * 100)
    }

    json_path = RESULTS_DIR / "resultats_climate.json"
    with open(json_path, "w") as f:
        json.dump(metrics_json, f, indent=2, ensure_ascii=False)
    print(f"\n   Résultats sauvegardés : {json_path}")

    # 8. Sauvegarde du dataset
    csv_path = RESULTS_DIR / "dataset_climatique.csv"
    df.to_csv(csv_path, index=False)
    print(f"   Dataset climatique exporté : {csv_path}")

    print("\n" + "=" * 60)
    print("MODULE CLIMATIQUE TERMINÉ ✅")
    print("=" * 60)


if __name__ == "__main__":
    main()
