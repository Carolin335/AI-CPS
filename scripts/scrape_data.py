"""
Scrapes the Eurovision Song Contest data from the Internet and stores it on the local
file system (Subgoal 2, step 1): contestants, final/semi-final votes and bookmaker odds.

Source: public release of the Eurovision Song Contest Dataset by Janne Spijkervet
(https://github.com/Spijkervet/eurovision-dataset), which itself is scraped from
the EurovisionWorld fansite (https://eurovisionworld.com). Coverage: 1956-2023.

Usage (from the repository root):
    python scripts/scrape_data.py

Afterwards run:
    python scripts/prepare_data.py
"""

import hashlib
import io
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone

import pandas as pd

BASE_URL = "https://github.com/Spijkervet/eurovision-dataset/releases/download/2023/"
RAW_DIR = os.path.join("data", "raw")
META_FILE = os.path.join(RAW_DIR, "scrape_metadata.json")

# Datei -> Spalten, die prepare_data.py später braucht
FILES = {
    "contestants.csv": ["year", "to_country_id", "to_country", "running_final", "place_final", "sf_num", "lyrics"],
    "votes.csv": ["year", "round", "from_country_id", "to_country_id", "total_points"],
    "betting_offices.csv": ["year", "contest_round", "country_name", "betting_score"],
}


def download(url: str, timeout: int = 60) -> bytes:
    """Lädt die Datei herunter (GitHub leitet auf einen Download-Server weiter)."""
    request = urllib.request.Request(url, headers={"User-Agent": "AI-CPS-ESC-Scraper/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"Download fehlgeschlagen: HTTP {response.status}")
        return response.read()


def validate(raw_bytes: bytes, required: list[str]) -> pd.DataFrame:
    """Prüft, ob die heruntergeladene Datei die erwartete Struktur hat."""
    df = pd.read_csv(io.BytesIO(raw_bytes))
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Spalten fehlen in der Quelle: {missing}")
    if len(df) < 1000:
        raise ValueError(f"Unerwartet wenige Zeilen: {len(df)}")
    return df


def main() -> int:
    os.makedirs(RAW_DIR, exist_ok=True)
    metadata = {
        "original_source": "https://eurovisionworld.com (via Spijkervet/eurovision-dataset)",
        "scraped_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": {},
    }
    for filename, required in FILES.items():
        url = BASE_URL + filename
        print(f"Lade {filename} von: {url}")
        try:
            raw_bytes = download(url)
            df = validate(raw_bytes, required)
        except Exception as exc:  # Netzwerk- oder Formatfehler verständlich ausgeben
            print(f"FEHLER bei {filename}: {exc}")
            return 1
        out_file = os.path.join(RAW_DIR, filename)
        with open(out_file, "wb") as f:  # Bytes unverändert speichern
            f.write(raw_bytes)
        metadata["files"][filename] = {
            "source_url": url,
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "rows": int(len(df)),
            "years": [int(df["year"].min()), int(df["year"].max())],
        }
        print(f"  gespeichert: {out_file} ({len(df)} Zeilen, {df['year'].min()}-{df['year'].max()})")

    with open(META_FILE, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadaten: {META_FILE}")
    print("Nächster Schritt: python scripts/prepare_data.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
