import os
import pandas as pd
import numpy as np

# Pfade definieren
raw_path = os.path.join("data", "raw", "contestants.csv")
out_dir = os.path.join("data", "processed")
os.makedirs(out_dir, exist_ok=True)

# 1. Rohdaten laden
df = pd.read_csv(raw_path)
print(f"Rohdaten geladen: {len(df)} Zeilen")

# 2. Feature Engineering & Relevante Spalten auswählen
df["lyrics_length"] = df["lyrics"].fillna("").apply(len)

features = ["year", "running_final", "lyrics_length"]
target = "place_final"
cols = features + [target]

# Nur Final-Teilnehmer mit vollständigen Werten behalten
df_clean = df[cols].dropna().copy()
df_clean = df_clean[df_clean["lyrics_length"] > 0]
print(f"Nach Filterung auf vollständige Final-Einträge: {len(df_clean)} Zeilen")

# 3. Ausreißer-Entfernung mittels IQR-Methode (1.5 * IQR)
Q1 = df_clean.quantile(0.25)
Q3 = df_clean.quantile(0.75)
IQR = Q3 - Q1

mask = ~((df_clean < (Q1 - 1.5 * IQR)) | (df_clean > (Q3 + 1.5 * IQR))).any(axis=1)
df_no_outliers = df_clean[mask].copy()
print(f"Nach IQR-Outlier-Removal: {len(df_no_outliers)} Zeilen (entfernt: {len(df_clean) - len(df_no_outliers)})")

# 4. Min-Max-Normalisierung auf [0, 1]
df_norm = (df_no_outliers - df_no_outliers.min()) / (df_no_outliers.max() - df_no_outliers.min())

# 5. Zufälliges Mischen & 80/20 Train-Test-Split
df_shuffled = df_norm.sample(frac=1, random_state=42).reset_index(drop=True)
split_idx = int(len(df_shuffled) * 0.8)

train_df = df_shuffled.iloc[:split_idx]
test_df = df_shuffled.iloc[split_idx:]
activation_df = test_df.iloc[[0]]  # 1 Beispielzeile für die Aktivierung

# 6. Die 4 Pflicht-CSVs speichern
df_shuffled.to_csv(os.path.join(out_dir, "joint_data_collection.csv"), index=False)
train_df.to_csv(os.path.join(out_dir, "training_data.csv"), index=False)
test_df.to_csv(os.path.join(out_dir, "test_data.csv"), index=False)
activation_df.to_csv(os.path.join(out_dir, "activation_data.csv"), index=False)

print("Fertig! Alle 4 CSV-Dateien wurden in 'data/processed/' gespeichert:")
print(f" - joint_data_collection.csv: {len(df_shuffled)} Zeilen")
print(f" - training_data.csv:         {len(train_df)} Zeilen")
print(f" - test_data.csv:             {len(test_df)} Zeilen")
print(f" - activation_data.csv:       {len(activation_df)} Zeile")