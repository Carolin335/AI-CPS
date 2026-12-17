"""
Applies trained models (ANN, OLS, or both from knowledgeBase) to activation_data.csv
and writes predictions to activationBase/prediction_results.csv.
Usage: python apply_solutions.py [sender|none] [ann|ols|both]
"""

import os
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

TARGET = "target_rel_place"
META = ["contest_year", "country", "n_finalists", "place_final"]  # nur Beschreibung


def resolve_paths(sender: str | None):
    if sender and sender.lower() != "none":
        base = f"/tmp/{sender}"
    elif os.path.exists("/tmp/activationBase"):
        base = "/tmp"
    else:
        base = None

    if base:
        return os.path.join(base, "activationBase"), os.path.join(base, "knowledgeBase")
    return os.path.join("data", "processed"), os.path.join("data", "knowledgeBase")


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


def to_rank(rel_place, n_finalists):
    """Relative Platzierung (0 = Sieg, 1 = letzter Platz) in Platz 1..n umrechnen."""
    return np.clip(1 + rel_place * (n_finalists - 1), 1, n_finalists)


def apply_solutions(sender: str | None = None, mode: str = "both"):
    activation_dir, knowledge_dir = resolve_paths(sender)

    act_df = pd.read_csv(os.path.join(activation_dir, "activation_data.csv"))
    features = [c for c in act_df.columns if c not in META + [TARGET]]
    X_act = act_df[features]
    result_df = act_df[[c for c in META if c in act_df.columns]].copy()

    if mode in ("ann", "both"):
        # TensorFlow nur laden, wenn das ANN gebraucht wird (OLS-Lauf bleibt schnell)
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf

        ann_model = tf.keras.models.load_model(os.path.join(knowledge_dir, "currentAiSolution.keras"))
        pred = ann_model.predict(X_act.values.astype("float32"), verbose=0).ravel()
        result_df["pred_rel_place_ann"] = pred
        result_df["pred_place_ann"] = to_rank(pred, act_df["n_finalists"]).round(1)

    if mode in ("ols", "both"):
        pred = predict_from_ols_xml(os.path.join(knowledge_dir, "currentOlsSolution.xml"), X_act)
        result_df["pred_rel_place_ols"] = pred
        result_df["pred_place_ols"] = to_rank(pred, act_df["n_finalists"]).round(1)

    out_path = os.path.join(activation_dir, "prediction_results.csv")
    result_df.to_csv(out_path, index=False)

    print(f"=== Live-Aktivierung (Modus: {mode.upper()}) ===")
    print(result_df.to_string(index=False))
    print(f"\nErgebnis gespeichert unter: {out_path}")


if __name__ == "__main__":
    sender_arg = sys.argv[1] if len(sys.argv) > 1 else None
    mode_arg = sys.argv[2].lower() if len(sys.argv) > 2 else "both"
    apply_solutions(sender_arg, mode_arg)
