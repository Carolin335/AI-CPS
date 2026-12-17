"""
Creates and trains both an Artificial Neural Network (ANN, TensorFlow/Keras) and an
Ordinary Least Squares (OLS) regression model (statsmodels) for predicting the relative
Eurovision Song Contest (ESC) final placement (0 = winner, 1 = last place).
Compatible with both local execution and the AI-CPS Docker volume (/tmp/[sender]/...).
Usage: python create_solutions.py [sender]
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

# Hyperparameter (per 5-facher Kreuzvalidierung auf den Trainingsdaten gewählt)
LR = 0.003
EPOCHS = 150
BATCH_SIZE = 32
HIDDEN_LAYERS = (16, 8)
L2_PENALTY = 1e-3  # Gewichtsstrafe gegen Überanpassung
SEED = 42

TARGET = "target_rel_place"
META = ["contest_year", "country", "n_finalists", "place_final"]  # nur Beschreibung


def feature_columns(df: pd.DataFrame) -> list[str]:
    """Alle Spalten außer Zielgröße und Beschreibungsspalten sind Modell-Eingaben."""
    return [c for c in df.columns if c not in META + [TARGET]]


def resolve_paths(sender: str | None):
    """Ermittelt Trainings-, Test- und Modellordner für Docker (/tmp/...) oder lokal."""
    if sender:
        base = f"/tmp/{sender}"
    elif os.path.exists("/tmp/learningBase"):
        base = "/tmp"
    else:
        base = None

    if base:
        learning_dir = os.path.join(base, "learningBase")
        knowledge_dir = os.path.join(base, "knowledgeBase")
        # Struktur des learningBase-Images: train/ und validation/
        train_dir = os.path.join(learning_dir, "train")
        test_dir = os.path.join(learning_dir, "validation")
        if not os.path.exists(train_dir):
            train_dir = test_dir = learning_dir
    else:
        learning_dir = train_dir = test_dir = os.path.join("data", "processed")
        knowledge_dir = os.path.join("data", "knowledgeBase")

    os.makedirs(learning_dir, exist_ok=True)
    os.makedirs(knowledge_dir, exist_ok=True)
    return learning_dir, train_dir, test_dir, knowledge_dir


def build_ann(n_inputs: int) -> tf.keras.Model:
    """Verdrahtet das Feedforward-Netz: Eingaben -> 16 ReLU -> 8 ReLU -> 1 linear."""
    reg = tf.keras.regularizers.l2(L2_PENALTY)
    model = tf.keras.Sequential([tf.keras.Input(shape=(n_inputs,))])
    for units in HIDDEN_LAYERS:
        model.add(tf.keras.layers.Dense(units, activation="relu", kernel_regularizer=reg))
    model.add(tf.keras.layers.Dense(1, activation="linear"))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LR),
        loss="mse",
        metrics=["mse", "mae"],  # "mse" ohne L2-Strafterm, für die Lernkurven
    )
    return model


def plot_training_performance(train_mse, test_mse, learning_dir: str):
    """Speichert Trainings- & Test-Kurven (MSE je Epoche) als PNG und PDF in learningBase."""
    epochs_range = range(1, len(train_mse) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs_range, train_mse, label="Training MSE")
    plt.plot(epochs_range, test_mse, label="Test MSE")
    plt.xlabel("Epochs")
    plt.ylabel("Mean Squared Error (MSE)")
    plt.legend(loc="upper right")
    plt.title("ANN Training & Testing Curves (relative ESC placement)")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(learning_dir, "TrainingPerformance.png"))
    plt.savefig(os.path.join(learning_dir, "TrainingPerformance.pdf"))
    plt.close()


def save_ols_as_xml(ols_results, feature_names: list[str], filepath: str):
    """Speichert die OLS-Koeffizienten im XML-Format in der knowledgeBase."""
    root = ET.Element("OlsSolution", model="ESC_Placement_OLS", target=TARGET)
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
    learning_dir, train_dir, test_dir, knowledge_dir = resolve_paths(sender)

    # 1. Trainings- und Testdaten laden
    train_df = pd.read_csv(os.path.join(train_dir, "training_data.csv"))
    test_df = pd.read_csv(os.path.join(test_dir, "test_data.csv"))
    features = feature_columns(train_df)
    print(f"Merkmale ({len(features)}): {features}")

    X_train = train_df[features].values.astype("float32")
    y_train = train_df[TARGET].values.astype("float32")
    X_test = test_df[features].values.astype("float32")
    y_test = test_df[TARGET].values.astype("float32")

    # 2. ANN (Feedforward-Netz) mit TensorFlow/Keras verdrahten & trainieren
    tf.keras.utils.set_random_seed(SEED)  # reproduzierbare Gewichte
    ann_model = build_ann(len(features))
    ann_model.summary()

    history = ann_model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),  # nur Kurven-Monitoring, kein Early Stopping
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=0,
    )
    plot_training_performance(history.history["mse"], history.history["val_mse"], learning_dir)

    _, final_train_mse, final_train_mae = ann_model.evaluate(X_train, y_train, verbose=0)
    _, final_test_mse, final_test_mae = ann_model.evaluate(X_test, y_test, verbose=0)
    print(
        f"ANN Training abgeschlossen ({EPOCHS} Epochen) | "
        f"Test-MSE: {final_test_mse:.5f} | Test-MAE: {final_test_mae:.5f}"
    )

    # Trainingskennzahlen für den Bericht in learningBase ablegen (Subgoal 4)
    training_log = {
        "library": f"TensorFlow {tf.__version__}",
        "features": features,
        "target": TARGET,
        "architecture": f"{len(features)}-{'-'.join(map(str, HIDDEN_LAYERS))}-1, "
        f"ReLU hidden layers with L2 ({L2_PENALTY}), linear output",
        "optimizer": f"Adam (learning rate {LR})",
        "batch_size": BATCH_SIZE,
        "training_iterations_epochs": EPOCHS,
        "final_training_loss_mse": round(final_train_mse, 6),
        "final_training_mae": round(final_train_mae, 6),
        "final_test_loss_mse": round(final_test_mse, 6),
        "final_test_mae": round(final_test_mae, 6),
        "n_training_samples": int(len(X_train)),
        "n_test_samples": int(len(X_test)),
    }
    log_path = os.path.join(learning_dir, "TrainingLog.json")
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(training_log, f, indent=2)
    print(f"Trainingskennzahlen gespeichert unter: {log_path}")

    ann_path = os.path.join(knowledge_dir, "currentAiSolution.keras")
    ann_model.save(ann_path)
    print(f"ANN gespeichert unter: {ann_path}")

    # 3. OLS-Modell trainieren & als XML speichern
    X_train_ols = sm.add_constant(train_df[features])
    ols_model = sm.OLS(train_df[TARGET], X_train_ols).fit()
    print("\n--- OLS Regression Summary ---")
    print(ols_model.summary())

    ols_path = os.path.join(knowledge_dir, "currentOlsSolution.xml")
    save_ols_as_xml(ols_model, features, ols_path)
    print(f"OLS-Lösung gespeichert unter: {ols_path}")


if __name__ == "__main__":
    sender_arg = sys.argv[1] if len(sys.argv) > 1 else None
    create_solutions(sender_arg)
