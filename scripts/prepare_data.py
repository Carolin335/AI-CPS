"""
Prepares the scraped Eurovision data for training and testing (Subgoal 2).

Steps: feature engineering -> algorithmic outlier removal (IQR) -> algorithmic
min-max normalization -> 80/20 split -> activation entry.

Usage (from the repository root, after scripts/scrape_data.py):
    python scripts/prepare_data.py
"""

import json
import os

import pandas as pd

from esc_features import FEATURES, META, TARGET, build_feature_table

RAW_DIR = os.path.join("data", "raw")
OUT_DIR = os.path.join("data", "processed")
SEED = 42

# IQR-Ausreißerfilter nur auf stetige Merkmale anwenden: Bei 0/1-Merkmalen und bei
# odds_rank_rel (bis 2014 überall 0.5) wäre der IQR 0 und jede Abweichung ein "Ausreißer".
CONTINUOUS = ["year", "running_rel", "hist_place_5", "friendship"]

os.makedirs(OUT_DIR, exist_ok=True)

# 1. Rohdaten laden
contestants = pd.read_csv(os.path.join(RAW_DIR, "contestants.csv"))
votes = pd.read_csv(os.path.join(RAW_DIR, "votes.csv"))
betting = pd.read_csv(os.path.join(RAW_DIR, "betting_offices.csv"))
print(f"Rohdaten geladen: {len(contestants)} Beiträge, {len(votes)} Wertungen, {len(betting)} Quoten")

# 2. Feature Engineering: eine Zeile pro Finalteilnahme
df = build_feature_table(contestants, votes, betting)
friendship_fill = df.attrs["friendship_fill"]
df = df.dropna(subset=FEATURES + [TARGET])
print(f"Finalteilnahmen mit vollständigen Merkmalen: {len(df)} Zeilen")

# 3. Ausreißer-Entfernung mittels IQR-Methode (1.5 * IQR) auf stetigen Merkmalen
q1 = df[CONTINUOUS].quantile(0.25)
q3 = df[CONTINUOUS].quantile(0.75)
iqr = q3 - q1
mask = ~((df[CONTINUOUS] < (q1 - 1.5 * iqr)) | (df[CONTINUOUS] > (q3 + 1.5 * iqr))).any(axis=1)
removed = df[~mask]
df = df[mask].copy()
print(f"Nach IQR-Outlier-Removal: {len(df)} Zeilen (entfernt: {len(removed)})")

# 4. Min-Max-Normalisierung der Merkmale auf [0, 1]
#    (Zielgröße ist als relative Platzierung bereits auf [0, 1] skaliert)
mins = df[FEATURES].min()
maxs = df[FEATURES].max()
df[FEATURES] = (df[FEATURES] - mins) / (maxs - mins)

scaling = {
    "min": mins.to_dict(),
    "max": maxs.to_dict(),
    "friendship_fill_raw": friendship_fill,
    "iqr_bounds": {c: [float(q1[c] - 1.5 * iqr[c]), float(q3[c] + 1.5 * iqr[c])] for c in CONTINUOUS},
}
with open(os.path.join(OUT_DIR, "scaling_parameters.json"), "w", encoding="utf-8") as f:
    json.dump(scaling, f, indent=2)

# 5. Zufälliges Mischen & 80/20 Train-Test-Split
df_shuffled = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
split_idx = int(len(df_shuffled) * 0.8)
train_df = df_shuffled.iloc[:split_idx]
test_df = df_shuffled.iloc[split_idx:]
activation_df = test_df.iloc[[0]]  # 1 Beispielzeile für die Aktivierung

# 6. Die 4 Pflicht-CSVs speichern
df_shuffled.to_csv(os.path.join(OUT_DIR, "joint_data_collection.csv"), index=False)
train_df.to_csv(os.path.join(OUT_DIR, "training_data.csv"), index=False)
test_df.to_csv(os.path.join(OUT_DIR, "test_data.csv"), index=False)
activation_df.to_csv(os.path.join(OUT_DIR, "activation_data.csv"), index=False)

print("Fertig! Alle 4 CSV-Dateien wurden in 'data/processed/' gespeichert:")
print(f" - joint_data_collection.csv: {len(df_shuffled)} Zeilen")
print(f" - training_data.csv:         {len(train_df)} Zeilen")
print(f" - test_data.csv:             {len(test_df)} Zeilen")
print(f" - activation_data.csv:       {len(activation_df)} Zeile "
      f"({activation_df['country'].iloc[0]} {activation_df['contest_year'].iloc[0]})")
print(f"Spalten: {META} (nur Beschreibung) | Merkmale: {FEATURES} | Ziel: {TARGET}")
