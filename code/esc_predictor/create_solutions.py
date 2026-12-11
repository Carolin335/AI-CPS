"""
Creates and trains both an Artificial Neural Network (ANN / MLPRegressor) and an
Ordinary Least Squares (OLS) regression model for predicting Eurovision Song Contest (ESC)
final placements.
Compatible with both local execution and the AI-CPS Docker volume (/tmp/[sender]/...).
"""

import os
import sys
import xml.etree.ElementTree as ET
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neural_network import MLPRegressor

# Hyperparameter
LR = 0.005
EPOCHS = 300
FEATURES = ["year", "running_final", "lyrics_length"]
TARGET = "place_final"


def resolve_paths(sender: str | None):
    """Ermittelt die Basispfade für Docker (/tmp/...) oder lokale Ausführung."""
    if sender:
        base = f"/tmp/{sender}"
    elif os.path.exists("/tmp/learningBase"):
        base = "/tmp"
    else:
        base = None

    if base:
        learning_dir = os.path.join(base, "learningBase")
        knowledge_dir = os.path.join(base, "knowledgeBase")
    else:
        learning_dir = os.path.join("data", "processed")
        knowledge_dir = os.path.join("data", "knowledgeBase")

    os.makedirs(learning_dir, exist_ok=True)
    os.makedirs(knowledge_dir, exist_ok=True)
    return learning_dir, knowledge_dir


def plot_training_performance(loss_curve, val_losses, learning_dir: str):
    """Speichert Training- & Validation-Loss-Verlauf als PNG und PDF in learningBase."""
    epochs_range = range(1, len(loss_curve) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs_range, loss_curve, label="Training Loss (MSE)")
    plt.plot(epochs_range, val_losses, label="Validation Loss (MSE)")
    plt.xlabel("Epochs")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.legend(loc="upper right")
    plt.title("ANN Training & Validation Loss (MSE)")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(learning_dir, "TrainingPerformance.png"))
    plt.savefig(os.path.join(learning_dir, "TrainingPerformance.pdf"))
    plt.close()


def save_ols_as_xml(ols_results, feature_names: list[str], filepath: str):
    """Speichert die OLS-Koeffizienten im XML-Format in der knowledgeBase."""
    root = ET.Element("OlsSolution", model="ESC_Placement_OLS")
    summary_elem = ET.SubElement(root, "Metrics")
    summary_elem.set("r_squared", f"{ols_results.rsquared:.6f}")
    summary_elem.set("adj_r_squared", f"{ols_results.rsquared_adj:.6f}")
    summary_elem.set("aic", f"{ols_results.aic:.4f}")

    params_elem = ET.SubElement(root, "Parameters")
    param_names = ["const"] + feature_names
    for name, coef, pval in zip(param_names, ols_results.params, ols_results.pvalues):
        p = ET.SubElement(params_elem, "Parameter")
        p.set("name", name)
        p.set("coefficient", f"{coef:.8f}")
        p.set("p_value", f"{pval:.8f}")

    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(filepath, encoding="utf-8", xml_declaration=True)


def create_solutions(sender: str | None = None):
    learning_dir, knowledge_dir = resolve_paths(sender)

    # 1. Trainings- und Testdaten laden
    train_df = pd.read_csv(os.path.join(learning_dir, "training_data.csv"))
    test_df = pd.read_csv(os.path.join(learning_dir, "test_data.csv"))

    X_train = train_df[FEATURES].values
    y_train = train_df[TARGET].values
    X_val = test_df[FEATURES].values
    y_val = test_df[TARGET].values

    # 2. ANN (Multi-Layer Perceptron) erstellen & epochenweise trainieren
    ann_model = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        learning_rate_init=LR,
        max_iter=1,
        warm_start=True,
        random_state=42,
    )

    train_losses = []
    val_losses = []
    for _ in range(EPOCHS):
        ann_model.fit(X_train, y_train)
        train_losses.append(mean_squared_error(y_train, ann_model.predict(X_train)))
        val_losses.append(mean_squared_error(y_val, ann_model.predict(X_val)))

    plot_training_performance(train_losses, val_losses, learning_dir)

    ann_mae = mean_absolute_error(y_val, ann_model.predict(X_val))
    print(f"ANN Training abgeschlossen ({EPOCHS} Epochen) | Val-MSE: {val_losses[-1]:.5f} | Val-MAE: {ann_mae:.5f}")

    ann_path = os.path.join(knowledge_dir, "currentAiSolution.pkl")
    joblib.dump(ann_model, ann_path)
    print(f"ANN gespeichert unter: {ann_path}")

    # 3. OLS-Modell trainieren & als XML speichern
    X_train_ols = sm.add_constant(train_df[FEATURES])
    ols_model = sm.OLS(train_df[TARGET], X_train_ols).fit()
    print("\n--- OLS Regression Summary ---")
    print(ols_model.summary())

    ols_path = os.path.join(knowledge_dir, "currentOlsSolution.xml")
    save_ols_as_xml(ols_model, FEATURES, ols_path)
    print(f"OLS-Lösung gespeichert unter: {ols_path}")


if __name__ == "__main__":
    sender_arg = sys.argv[1] if len(sys.argv) > 1 else None
    create_solutions(sender_arg)
    