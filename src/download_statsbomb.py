"""
Download StatsBomb Open Data for the Premier League 2015/16 season.

Saves into data/raw/statsbomb/ with the same layout as the StatsBomb repository:
    matches/2/27.json, events/<match_id>.json, lineups/<match_id>.json

About 1.1 GB for 380 matches. Files already on disk are skipped, so the script
can be re-run after an interruption.

Usage:  python src/download_statsbomb.py
Data licence: StatsBomb Open Data terms - https://github.com/statsbomb/open-data
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMPETITION_ID, SEASON_ID = 2, 27          # Premier League, 2015/16
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "statsbomb"


def fetch(rel_path: str) -> Path:
    dest = OUT / rel_path
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(f"{BASE}/{rel_path}", timeout=60) as r:
                dest.write_bytes(r.read())
            return dest
        except Exception as exc:  # network hiccup - retry
            if attempt == 2:
                raise
            print(f"  retry {rel_path}: {exc}")
            time.sleep(2)


def main() -> None:
    matches_file = fetch(f"matches/{COMPETITION_ID}/{SEASON_ID}.json")
    matches = json.loads(matches_file.read_text(encoding="utf-8"))
    print(f"{len(matches)} matches in the season")
    for i, m in enumerate(matches, 1):
        mid = m["match_id"]
        fetch(f"events/{mid}.json")
        fetch(f"lineups/{mid}.json")
        if i % 20 == 0 or i == len(matches):
            print(f"  {i}/{len(matches)} matches downloaded")
            sys.stdout.flush()
    print(f"Done -> {OUT}")


if __name__ == "__main__":
    main()
