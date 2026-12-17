"""
Evaluates both trained models (ANN and OLS from knowledgeBase) on test_data.csv and
stores performance indicators, comparative scatter plots and diagnostic plots
(residuals & Q-Q) in learningBase.
Usage: python evaluate_solutions.py [sender]
"""

import json
import os
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # TensorFlow-Infomeldungen ausblenden

import matplotlib

matplotlib.use("Agg")  # ohne Bildschirm (Docker) plotten
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

TARGET = "target_rel_place"
META = ["contest_year", "country", "n_finalists", "place_final"]  # nur Beschreibung


def resolve_paths(sender: str | None):
    """Ermittelt Testdaten-, Ausgabe- und Modellordner für Docker (/tmp/...) oder lokal."""
    if sender:
        base = f"/tmp/{sender}"
    elif os.path.exists("/tmp/learningBase"):
        base = "/tmp"
    else:
        base = None

    if base:
        learning_dir = os.path.join(base, "learningBase")
        test_dir = os.path.join(learning_dir, "validation")
        if not os.path.exists(test_dir):
            test_dir = learning_dir
        return test_dir, learning_dir, os.path.join(base, "knowledgeBase")

    local = os.path.join("data", "processed")
    return local, local, os.path.join("data", "knowledgeBase")


def predict_from_ols_xml(xml_path: str, X_df: pd.DataFrame) -> np.ndarray:
    """Wendet die gespeicherten OLS-Koeffizienten an (Merkmale laut XML)."""
    root = ET.parse(xml_path).getroot()
    params = {
        p.attrib["name"]: float(p.attrib["coefficient"])
        for p in root.findall("./Parameters/Parameter")
    }
    preds = np.full(len(X_df), params.pop("const"), dtype=float)
    for feat, coef in params.items():
        preds += coef * X_df[feat].values
    return preds


def to_ranks(rel_place: np.ndarray, n_finalists: np.ndarray) -> np.ndarray:
    """Relative Platzierung (0..1) zurück in Platz 1..n umrechnen."""
    return 1 + rel_place * (n_finalists - 1)


def evaluate_solutions(sender: str | None = None):
    test_dir, out_dir, knowledge_dir = resolve_paths(sender)

    test_df = pd.read_csv(os.path.join(test_dir, "test_data.csv"))
    features = [c for c in test_df.columns if c not in META + [TARGET]]
    X_test = test_df[features]
    y_test = test_df[TARGET].values
    n_fin = test_df["n_finalists"].values

    # 1. Vorhersagen laden
    ann_model = tf.keras.models.load_model(os.path.join(knowledge_dir, "currentAiSolution.keras"))
    y_pred_ann = ann_model.predict(X_test.values.astype("float32"), verbose=0).ravel()
    y_pred_ols = predict_from_ols_xml(os.path.join(knowledge_dir, "currentOlsSolution.xml"), X_test)

    # 2. Metriken: auf relativer Skala und als mittlere Abweichung in Plätzen
    true_rank = to_ranks(y_test, n_fin)
    metrics = {}
    for name, pred in [("ANN", y_pred_ann), ("OLS", y_pred_ols)]:
        metrics[name] = {
            "MSE": float(mean_squared_error(y_test, pred)),
            "MAE": float(mean_absolute_error(y_test, pred)),
            "R2": float(r2_score(y_test, pred)),
            "MAE_places": float(np.mean(np.abs(to_ranks(pred, n_fin) - true_rank))),
        }
    # Referenz ohne Modell: für jeden Beitrag die Mitte des Feldes tippen
    naive = np.full(len(y_test), 0.5)
    metrics["Naive (always middle)"] = {
        "MSE": float(mean_squared_error(y_test, naive)),
        "MAE": float(mean_absolute_error(y_test, naive)),
        "R2": float(r2_score(y_test, naive)),
        "MAE_places": float(np.mean(np.abs(to_ranks(naive, n_fin) - true_rank))),
    }

    print("=== Test-Set Evaluation (ANN vs. OLS) ===")
    for name, m in metrics.items():
        print(
            f"{name:22s} -> MSE: {m['MSE']:.5f} | MAE: {m['MAE']:.5f} | "
            f"R²: {m['R2']:.4f} | Ø Abweichung: {m['MAE_places']:.2f} Plätze"
        )
    with open(os.path.join(out_dir, "EvaluationMetrics.json"), "w", encoding="utf-8") as f:
        json.dump({"n_test_samples": int(len(y_test)), "metrics": metrics}, f, indent=2)

    # 3. Scatter-Plot (Predicted vs. Actual)
    plt.figure(figsize=(10, 5))
    plt.scatter(y_test, y_pred_ann, alpha=0.5, label=f"ANN (R²={metrics['ANN']['R2']:.3f})")
    plt.scatter(y_test, y_pred_ols, alpha=0.5, label=f"OLS (R²={metrics['OLS']['R2']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Ideal Fit")
    plt.xlabel("Actual relative placement (0 = winner, 1 = last)")
    plt.ylabel("Predicted relative placement")
    plt.title("Scatter Plot: Actual vs. Predicted ESC Placement (ANN vs. OLS)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "EvaluationComparison.png"))
    plt.close()

    # 4. Diagnostic Plots (Residuals vs. Fitted & Q-Q Plots für Subgoal 4 & 5)
    res_ann = y_test - y_pred_ann
    res_ols = y_test - y_pred_ols

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes[0, 0].scatter(y_pred_ann, res_ann, alpha=0.5, color="tab:blue")
    axes[0, 0].axhline(0, color="black", linestyle="--")
    axes[0, 0].set_title("ANN Diagnostic: Residuals vs. Fitted")
    axes[0, 0].set_xlabel("Fitted Values")
    axes[0, 0].set_ylabel("Residuals")

    sm.qqplot(res_ann, line="45", fit=True, ax=axes[0, 1])
    axes[0, 1].set_title("ANN Diagnostic: Normal Q-Q Plot")

    axes[1, 0].scatter(y_pred_ols, res_ols, alpha=0.5, color="tab:orange")
    axes[1, 0].axhline(0, color="black", linestyle="--")
    axes[1, 0].set_title("OLS Diagnostic: Residuals vs. Fitted")
    axes[1, 0].set_xlabel("Fitted Values")
    axes[1, 0].set_ylabel("Residuals")

    sm.qqplot(res_ols, line="45", fit=True, ax=axes[1, 1])
    axes[1, 1].set_title("OLS Diagnostic: Normal Q-Q Plot")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "DiagnosticPlots_ANN_OLS.png"))
    plt.close()
    print("Plots gespeichert: EvaluationComparison.png, DiagnosticPlots_ANN_OLS.png")


if __name__ == "__main__":
    sender_arg = sys.argv[1] if len(sys.argv) > 1 else None
    evaluate_solutions(sender_arg)
