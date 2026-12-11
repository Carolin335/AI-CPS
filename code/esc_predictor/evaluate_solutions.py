"""
Evaluates both trained models (ANN and OLS from knowledgeBase) on test_data.csv
and stores comparative scatter plots and diagnostic plots (residuals & Q-Q) in learningBase.
"""

import os
import sys
import xml.etree.ElementTree as ET
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FEATURES = ["year", "running_final", "lyrics_length"]
TARGET = "place_final"


def resolve_paths(sender: str | None):
    if sender:
        base = f"/tmp/{sender}"
    elif os.path.exists("/tmp/learningBase"):
        base = "/tmp"
    else:
        base = None

    if base:
        val_dir = os.path.join(base, "learningBase", "validation")
        if not os.path.exists(val_dir):
            val_dir = os.path.join(base, "learningBase")
        return val_dir, os.path.join(base, "knowledgeBase")

    return os.path.join("data", "processed"), os.path.join("data", "knowledgeBase")


def predict_from_ols_xml(xml_path: str, X_df: pd.DataFrame) -> np.ndarray:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    params = {
        p.attrib["name"]: float(p.attrib["coefficient"])
        for p in root.findall("./Parameters/Parameter")
    }
    preds = np.full(len(X_df), params["const"], dtype=float)
    for feat in FEATURES:
        preds += params[feat] * X_df[feat].values
    return preds


def evaluate_solutions(sender: str | None = None):
    val_dir, knowledge_dir = resolve_paths(sender)

    test_df = pd.read_csv(os.path.join(val_dir, "test_data.csv"))
    X_test = test_df[FEATURES]
    y_test = test_df[TARGET].values

    # 1. Vorhersagen laden
    ann_model = joblib.load(os.path.join(knowledge_dir, "currentAiSolution.pkl"))
    y_pred_ann = ann_model.predict(X_test.values)

    ols_path = os.path.join(knowledge_dir, "currentOlsSolution.xml")
    y_pred_ols = predict_from_ols_xml(ols_path, X_test)

    # 2. Metriken ausgeben
    metrics = {
        "ANN": {
            "MSE": mean_squared_error(y_test, y_pred_ann),
            "MAE": mean_absolute_error(y_test, y_pred_ann),
            "R2": r2_score(y_test, y_pred_ann),
        },
        "OLS": {
            "MSE": mean_squared_error(y_test, y_pred_ols),
            "MAE": mean_absolute_error(y_test, y_pred_ols),
            "R2": r2_score(y_test, y_pred_ols),
        },
    }

    print("=== Test-Set Evaluation (ANN vs. OLS) ===")
    for name, m in metrics.items():
        print(f"{name:4s} -> MSE: {m['MSE']:.5f} | MAE: {m['MAE']:.5f} | R²: {m['R2']:.5f}")

    # 3. Scatter-Plot (Predicted vs. Actual)
    plt.figure(figsize=(10, 5))
    plt.scatter(y_test, y_pred_ann, alpha=0.5, label=f"ANN (MAE={metrics['ANN']['MAE']:.3f})")
    plt.scatter(y_test, y_pred_ols, alpha=0.5, label=f"OLS (MAE={metrics['OLS']['MAE']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Ideal Fit")
    plt.xlabel("Actual Placement (normalized)")
    plt.ylabel("Predicted Placement (normalized)")
    plt.title("Scatter Plot: Actual vs. Predicted ESC Placement (ANN vs. OLS)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(val_dir, "EvaluationComparison.png"))
    plt.close()

    # 4. Diagnostic Plots (Residuals vs. Fitted & Q-Q Plots für Subgoal 4 & 5)
    res_ann = y_test - y_pred_ann
    res_ols = y_test - y_pred_ols

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # ANN Residuals vs. Fitted
    axes[0, 0].scatter(y_pred_ann, res_ann, alpha=0.5, color="tab:blue")
    axes[0, 0].axhline(0, color="black", linestyle="--")
    axes[0, 0].set_title("ANN Diagnostic: Residuals vs. Fitted")
    axes[0, 0].set_xlabel("Fitted Values")
    axes[0, 0].set_ylabel("Residuals")

    # ANN Q-Q Plot
    sm.qqplot(res_ann, line="45", fit=True, ax=axes[0, 1])
    axes[0, 1].set_title("ANN Diagnostic: Normal Q-Q Plot")

    # OLS Residuals vs. Fitted
    axes[1, 0].scatter(y_pred_ols, res_ols, alpha=0.5, color="tab:orange")
    axes[1, 0].axhline(0, color="black", linestyle="--")
    axes[1, 0].set_title("OLS Diagnostic: Residuals vs. Fitted")
    axes[1, 0].set_xlabel("Fitted Values")
    axes[1, 0].set_ylabel("Residuals")

    # OLS Q-Q Plot
    sm.qqplot(res_ols, line="45", fit=True, ax=axes[1, 1])
    axes[1, 1].set_title("OLS Diagnostic: Normal Q-Q Plot")

    plt.tight_layout()
    plt.savefig(os.path.join(val_dir, "DiagnosticPlots_ANN_OLS.png"))
    plt.close()
    print("Diagnostic Plots gespeichert unter: DiagnosticPlots_ANN_OLS.png")


if __name__ == "__main__":
    sender_arg = sys.argv[1] if len(sys.argv) > 1 else None
    evaluate_solutions(sender_arg)
    