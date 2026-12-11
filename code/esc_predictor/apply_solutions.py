"""
Applies trained models (ANN, OLS, or both from knowledgeBase) to activation_data.csv
and writes predictions to activationBase/prediction_results.csv.
Usage: python apply_solutions.py [sender|none] [ann|ols|both]
"""

import os
import sys
import xml.etree.ElementTree as ET
import joblib
import numpy as np
import pandas as pd

FEATURES = ["year", "running_final", "lyrics_length"]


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


def apply_solutions(sender: str | None = None, mode: str = "both"):
    activation_dir, knowledge_dir = resolve_paths(sender)

    act_df = pd.read_csv(os.path.join(activation_dir, "activation_data.csv"))
    X_act = act_df[FEATURES]
    result_df = act_df.copy()

    if mode in ("ann", "both"):
        ann_model = joblib.load(os.path.join(knowledge_dir, "currentAiSolution.pkl"))
        result_df["pred_place_ann"] = ann_model.predict(X_act.values)

    if mode in ("ols", "both"):
        ols_path = os.path.join(knowledge_dir, "currentOlsSolution.xml")
        result_df["pred_place_ols"] = predict_from_ols_xml(ols_path, X_act)

    out_path = os.path.join(activation_dir, "prediction_results.csv")
    result_df.to_csv(out_path, index=False)

    print(f"=== Live-Aktivierung (Modus: {mode.upper()}) ===")
    print(result_df.to_string(index=False))
    print(f"\nErgebnis gespeichert unter: {out_path}")


if __name__ == "__main__":
    sender_arg = sys.argv[1] if len(sys.argv) > 1 else None
    mode_arg = sys.argv[2].lower() if len(sys.argv) > 2 else "both"
    apply_solutions(sender_arg, mode_arg)

    