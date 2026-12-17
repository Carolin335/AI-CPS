"""
Feature engineering for the ESC placement prediction (shared by prepare_data.py and
code/esc_predictor/predict_esc.py).

Every feature only uses information that is known BEFORE the final of a given year,
so the target (final placement) never leaks into the inputs.

Features
--------
year              Contest year
running_rel       Running order in the final, relative (0 = first, 1 = last)
hist_place_5      Mean relative result of the country in its last 5 participations
                  (0 = winner, 1 = last place or not qualified); 0.5 for newcomers
friendship        Average share of points the countries voting this year gave to the
                  country in the previous 10 finals (voting blocs, diaspora)
lyrics_english    1 if the lyrics are mainly English, else 0
auto_qualified    1 if the country skipped the semi-final (Big 5 / host), else 0
odds_rank_rel     Bookmaker rank among the finalists, relative (0 = favourite);
                  0.5 if no odds are available (before 2015)
has_odds          1 if bookmaker odds are available, else 0

Target
------
target_rel_place  Relative final placement: (place - 1) / (number of finalists - 1),
                  i.e. 0 = winner, 1 = last place. Comparable across years with
                  different numbers of finalists.
"""

import re

import numpy as np
import pandas as pd

FEATURES = [
    "year",
    "running_rel",
    "hist_place_5",
    "friendship",
    "lyrics_english",
    "auto_qualified",
    "odds_rank_rel",
    "has_odds",
]
TARGET = "target_rel_place"
# Beschreibende Spalten, die NICHT ins Modell gehen (für Ausgabe/Lesbarkeit)
META = ["contest_year", "country", "n_finalists", "place_final"]

HISTORY_WINDOW = 5      # letzte Teilnahmen für hist_place_5
FRIENDSHIP_WINDOW = 10  # Jahre für friendship
ENGLISH_THRESHOLD = 0.15
FIRST_YEAR = 1957       # 1956 wurden keine Punkte veröffentlicht

# Häufige englische Funktionswörter; deren Anteil zeigt, ob ein Text englisch ist
_EN_WORDS = set(
    "the you and i me my to a it in of love is be your we that all on for don't i'm can".split()
)


def english_share(text) -> float:
    """Anteil englischer Funktionswörter im Liedtext (NaN, wenn kein Text vorhanden)."""
    if not isinstance(text, str) or not text.strip():
        return np.nan
    words = re.findall(r"[a-z']+", text.lower())
    if not words:
        return np.nan
    return sum(w in _EN_WORDS for w in words) / len(words)


def participation_table(contestants: pd.DataFrame) -> pd.DataFrame:
    """Eine Zeile pro Teilnahme (Jahr x Land) mit relativem Ergebnis."""
    c = contestants[contestants["year"] >= FIRST_YEAR].copy()
    n_fin = c.dropna(subset=["place_final"]).groupby("year").size().rename("n_finalists")
    c = c.join(n_fin, on="year")
    # Nicht fürs Finale qualifiziert = schlechter als der Letzte (1.0)
    c["rel_place"] = np.where(
        c["place_final"].notna(),
        (c["place_final"] - 1) / (c["n_finalists"] - 1),
        1.0,
    )
    return c


def country_history(part: pd.DataFrame) -> pd.Series:
    """Mittleres relatives Ergebnis der letzten Teilnahmen (nur Vorjahre)."""
    part = part.sort_values(["to_country_id", "year"])
    hist = part.groupby("to_country_id")["rel_place"].transform(
        lambda s: s.shift(1).rolling(HISTORY_WINDOW, min_periods=1).mean()
    )
    return hist.reindex(part.index)


def voting_tables(votes: pd.DataFrame):
    """Normierte Punkte je (Jahr, Geber, Empfänger) aus den Finals + Geberländer je Jahr."""
    vf = votes[votes["round"] == "final"].copy()
    # Normierung je Geberland und Jahr: funktioniert für alle Punktesysteme (12er, Jury+Tele)
    vf["max_given"] = vf.groupby(["year", "from_country_id"])["total_points"].transform("max")
    vf = vf[vf["max_given"] > 0]
    vf["norm_pts"] = vf["total_points"] / vf["max_given"]
    pairs = (
        vf.groupby(["from_country_id", "to_country_id", "year"])["norm_pts"].mean().sort_index()
    )
    voters = vf.groupby("year")["from_country_id"].apply(set).to_dict()
    return pairs, voters


def friendship(year: int, country: str, pairs: pd.Series, voters_by_year: dict) -> float:
    """Durchschnittlicher Punkteanteil, den die diesjährigen Geberländer dem Land
    in den letzten FRIENDSHIP_WINDOW Finals gegeben haben."""
    voters = voters_by_year.get(year)
    if voters is None:  # Zukunftsjahr: Geberländer des letzten bekannten Jahres
        voters = voters_by_year[max(voters_by_year)]
    values = []
    for voter in voters:
        if voter == country:
            continue
        try:
            history = pairs.loc[(voter, country)]
        except KeyError:
            continue
        history = history[(history.index >= year - FRIENDSHIP_WINDOW) & (history.index < year)]
        if len(history):
            values.append(history.mean())
    return float(np.mean(values)) if values else np.nan


def odds_table(betting: pd.DataFrame, name_to_id: dict) -> pd.DataFrame:
    """Relativer Buchmacher-Rang je (Jahr, Land) im Finale (0 = Favorit)."""
    b = betting[betting["contest_round"] == "final"].copy()
    b["to_country_id"] = b["country_name"].map(name_to_id)
    b = b.dropna(subset=["to_country_id", "betting_score"])
    b["win_prob"] = 1 / b["betting_score"]
    odds = b.groupby(["year", "to_country_id"])["win_prob"].mean().reset_index()
    rank = odds.groupby("year")["win_prob"].rank(ascending=False)
    n = odds.groupby("year")["win_prob"].transform("size")
    odds["odds_rank_rel"] = (rank - 1) / (n - 1)
    return odds[["year", "to_country_id", "odds_rank_rel"]]


def build_feature_table(contestants, votes, betting) -> pd.DataFrame:
    """Baut die Modelltabelle: eine Zeile pro Finalteilnahme, Merkmale + Zielgröße."""
    part = participation_table(contestants)
    part["hist_place_5"] = country_history(part)

    fin = part[part["place_final"].notna()].copy()
    pairs, voters_by_year = voting_tables(votes)
    fin["friendship"] = [
        friendship(y, k, pairs, voters_by_year) for y, k in zip(fin["year"], fin["to_country_id"])
    ]

    name_to_id = (
        contestants.drop_duplicates("to_country")
        .set_index("to_country")["to_country_id"]
        .to_dict()
    )
    fin = fin.merge(odds_table(betting, name_to_id), on=["year", "to_country_id"], how="left")

    fin["running_rel"] = (fin["running_final"] - 1) / (fin["n_finalists"] - 1)
    fin["lyrics_english"] = (fin["lyrics"].apply(english_share) > ENGLISH_THRESHOLD).astype(int)
    fin["auto_qualified"] = (
        (fin["year"] >= 2004) & fin["sf_num"].isna()
    ).astype(int)
    fin["has_odds"] = fin["odds_rank_rel"].notna().astype(int)
    fin["odds_rank_rel"] = fin["odds_rank_rel"].fillna(0.5)
    fin["hist_place_5"] = fin["hist_place_5"].fillna(0.5)  # Neulinge: Mittelfeld
    friendship_fill = float(fin["friendship"].median())     # Länder ohne Abstimmungshistorie
    fin["friendship"] = fin["friendship"].fillna(friendship_fill)
    fin[TARGET] = fin["rel_place"]

    fin["contest_year"] = fin["year"]
    fin["country"] = fin["to_country"]
    table = fin[META + FEATURES + [TARGET]].reset_index(drop=True)
    table.attrs["friendship_fill"] = friendship_fill
    return table
