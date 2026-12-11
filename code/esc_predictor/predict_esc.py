import xml.etree.ElementTree as ET
import joblib
import numpy as np
import pandas as pd

# Min/Max-Werte aus dem ursprünglichen ESC-Datensatz für Rück- und Hinrechnung
raw_df = pd.read_csv("data/raw/contestants.csv")
raw_df["lyrics_length"] = raw_df["lyrics"].fillna("").astype(str).str.len()
clean_df = raw_df[["year", "running_final", "lyrics_length", "place_final"]].dropna()

# Ausreißer-Grenzen analog zu prepare_data.py
for col in ["year", "running_final", "lyrics_length", "place_final"]:
    q1, q3 = clean_df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    clean_df = clean_df[(clean_df[col] >= q1 - 1.5 * iqr) & (clean_df[col] <= q3 + 1.5 * iqr)]

mins = clean_df.min()
maxs = clean_df.max()

ann_model = joblib.load("data/knowledgeBase/currentAiSolution.pkl")
tree = ET.parse("data/knowledgeBase/currentOlsSolution.xml")
ols_params = {p.attrib["name"]: float(p.attrib["coefficient"]) for p in tree.findall("./Parameters/Parameter")}

print("=== Eurovision Song Contest Platzierungs-Vorhersage ===")
year = float(input(f"Jahr eingeben (z.B. 2025): "))
running = float(input(f"Startplatz im Finale (1 bis {int(maxs['running_final'])}): "))
lyrics_len = float(input("Länge des Songtexts in Zeichen (z.B. 1200): "))

# Eingaben auf [0, 1] normalisieren
x_norm = np.array([[
    (year - mins["year"]) / (maxs["year"] - mins["year"]),
    (running - mins["running_final"]) / (maxs["running_final"] - mins["running_final"]),
    (lyrics_len - mins["lyrics_length"]) / (maxs["lyrics_length"] - mins["lyrics_length"]),
]])

# Vorhersagen (normalisiert)
pred_ann_norm = float(ann_model.predict(x_norm)[0])
pred_ols_norm = float(
    ols_params["const"]
    + ols_params["year"] * x_norm[0, 0]
    + ols_params["running_final"] * x_norm[0, 1]
    + ols_params["lyrics_length"] * x_norm[0, 2]
)

# Zurück in echte Finalplatzierung umrechnen
place_ann = pred_ann_norm * (maxs["place_final"] - mins["place_final"]) + mins["place_final"]
place_ols = pred_ols_norm * (maxs["place_final"] - mins["place_final"]) + mins["place_final"]

print("\n--- Ergebnis ---")
print(f"Vorhergesagte Platzierung (ANN): Platz {round(place_ann)} (exakt: {place_ann:.2f})")
print(f"Vorhergesagte Platzierung (OLS): Platz {round(place_ols)} (exakt: {place_ols:.2f})")
