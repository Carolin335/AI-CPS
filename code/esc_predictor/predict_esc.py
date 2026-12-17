"""
Interactive ESC placement prediction for a live demo.
The country history (hist_place_5) and voting friendship are computed automatically
from the scraped raw data; only facts known before the final are asked for.

Usage (from the repository root, after prepare_data.py and create_solutions.py):
    python code/esc_predictor/predict_esc.py
"""

import json
import os
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # TensorFlow-Infomeldungen ausblenden

import numpy as np
import pandas as pd
import tensorflow as tf

sys.path.insert(0, "scripts")  # gemeinsames Feature Engineering wiederverwenden
from esc_features import (  # noqa: E402
    FEATURES,
    HISTORY_WINDOW,
    friendship,
    participation_table,
    voting_tables,
)


def ask_yes_no(question: str) -> int:
    return 1 if input(f"{question} (j/n): ").strip().lower() in ("j", "ja", "y", "yes") else 0


raw = pd.read_csv("data/raw/contestants.csv")
votes = pd.read_csv("data/raw/votes.csv")
with open("data/processed/scaling_parameters.json", encoding="utf-8") as f:
    scaling = json.load(f)

ann_model = tf.keras.models.load_model("data/knowledgeBase/currentAiSolution.keras")
ols_root = ET.parse("data/knowledgeBase/currentOlsSolution.xml").getroot()
ols_params = {p.attrib["name"]: float(p.attrib["coefficient"]) for p in ols_root.iter("Parameter")}

part = participation_table(raw)
name_to_id = raw.drop_duplicates("to_country").set_index("to_country")["to_country_id"].to_dict()
pairs, voters_by_year = voting_tables(votes)

print("=== Eurovision Song Contest Platzierungs-Vorhersage ===")
country = input("Land (englischer Name, z.B. Sweden): ").strip()
if country not in name_to_id:
    sys.exit(f"Unbekanntes Land. Beispiele: {', '.join(sorted(name_to_id)[:8])} ...")
country_id = name_to_id[country]
year = int(input("Jahr (z.B. 2027): "))
n_finalists = int(input("Anzahl Finalisten (z.B. 26): "))
running = int(input(f"Startplatz im Finale (1 bis {n_finalists}): "))
english = ask_yes_no("Wird überwiegend auf Englisch gesungen?")
auto_q = ask_yes_no("Direkt fürs Finale gesetzt (Big 5 / Gastgeber)?")
odds_in = input(f"Platz in den Wettquoten (1 = Favorit, leer = unbekannt): ").strip()

# Merkmale wie in prepare_data.py berechnen (nur Jahre vor dem eingegebenen Jahr)
history = part[(part["to_country_id"] == country_id) & (part["year"] < year)]
hist_place = history.sort_values("year")["rel_place"].tail(HISTORY_WINDOW).mean()
hist_place = 0.5 if np.isnan(hist_place) else hist_place
friend = friendship(year, country_id, pairs, voters_by_year)
friend = scaling["friendship_fill_raw"] if np.isnan(friend) else friend

raw_features = {
    "year": year,
    "running_rel": (running - 1) / (n_finalists - 1),
    "hist_place_5": hist_place,
    "friendship": friend,
    "lyrics_english": english,
    "auto_qualified": auto_q,
    "odds_rank_rel": (int(odds_in) - 1) / (n_finalists - 1) if odds_in else 0.5,
    "has_odds": 1 if odds_in else 0,
}

# Mit denselben Min/Max-Werten wie die Trainingsdaten normalisieren
x = np.array([[
    (raw_features[f] - scaling["min"][f]) / (scaling["max"][f] - scaling["min"][f])
    for f in FEATURES
]], dtype="float32")

pred_ann = float(ann_model.predict(x, verbose=0).ravel()[0])
pred_ols = ols_params["const"] + sum(ols_params[f] * x[0, i] for i, f in enumerate(FEATURES))


def to_place(rel):
    return float(np.clip(1 + rel * (n_finalists - 1), 1, n_finalists))


print("\n--- Berechnete Merkmale ---")
print(f"Ø Ergebnis der letzten {HISTORY_WINDOW} Teilnahmen: {hist_place:.2f} (0 = Sieg, 1 = Letzter)")
print(f"Punkte-Freundschaft der Geberländer: {friend:.3f}")
if year > max(voters_by_year):
    print(f"Hinweis: Nach {max(voters_by_year)} liegen keine Daten vor; "
          f"es werden die Geberländer von {max(voters_by_year)} verwendet.")
print("\n--- Ergebnis ---")
print(f"Vorhergesagte Platzierung (ANN): Platz {round(to_place(pred_ann))} (exakt: {to_place(pred_ann):.1f})")
print(f"Vorhergesagte Platzierung (OLS): Platz {round(to_place(pred_ols))} (exakt: {to_place(pred_ols):.1f})")
