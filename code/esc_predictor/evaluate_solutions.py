"""
Evaluates both trained models (ANN and OLS from knowledgeBase) on test_data.csv
and stores a comparative evaluation chart and report in learningBase.
"""

import os
import sys
import xml.etree.ElementTree as ET
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
        return (
            os.path.join(base, "learningBase"),
            os.path.join(base, "knowledgeBase"),
        )
    return (
        os.path.join("data", "processed"),
        os.path.join("data", "knowledgeBase"),
    )


def predict_from_ols_xml(xml_path: str, X_df: pd.DataFrame) -> np.ndarray:
    """Liest die OLS-Parameter aus currentOlsSolution.xml aus und berechnet Vorhersagen."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    params = {}
    for p in root.findall("./Parameters/Parameter"):
        params[p.attrib["name"]] = float(p.attrib["coefficient"])

    preds = np.full(len(X_df), params["const"], dtype=float)
    for feat in FEATURES:
        preds += params[feat] * X_df[feat].values
    return preds


def evaluate_solutions(sender: str | None = None):
    learning_dir, knowledge_dir = resolve_paths(sender)

    test_df = pd.read_csv(os.path.join(learning_dir, "test_data.csv"))
    X_test = test_df[FEATURES]
    y_test = test_df[TARGET].values

    # 1. ANN laden & vorhersagen
    ann_model = joblib.load(os.path.join(knowledge_dir, "currentAiSolution.pkl"))
    y_pred_ann = ann_model.predict(X_test.values)

    # 2. OLS aus XML laden & vorhersagen
    ols_path = os.path.join(knowledge_dir, "currentOlsSolution.xml")
    y_pred_ols = predict_from_ols_xml(ols_path, X_test)

    # 3. Metriken berechnen & vergleichen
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
    for model_name, m in metrics.items():
        print(f"{model_name:4s} -> MSE: {m['MSE']:.5f} | MAE: {m['MAE']:.5f} | R²: {m['R2']:.5f}")

    # 4. Vergleichsplot speichern
    plt.figure(figsize=(10, 5))
    plt.scatter(y_test, y_pred_ann, alpha=0.5, label=f"ANN (MAE={metrics['ANN']['MAE']:.3f})")
    plt.scatter(y_test, y_pred_ols, alpha=0.5, label=f"OLS (MAE={metrics['OLS']['MAE']:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Ideale Vorhersage")
    plt.xlabel("Tatsächliche Platzierung (normalisiert)")
    plt.ylabel("Vorhergesagte Platzierung (normalisiert)")
    plt.title("Test-Evaluation: ANN vs. OLS")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(learning_dir, "EvaluationComparison.png"))
    plt.close()


if __name__ == "__main__":
    sender_arg = sys.argv[1] if len(sys.argv) > 1 else None
    evaluate_solutions(sender_arg)
    