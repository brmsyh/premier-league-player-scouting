"""
Cut the full Transfermarkt files down to what this project needs.

The full files are too large for a GitHub browser upload, so the repository ships the
subsets this script writes. Re-run it only if you want to rebuild them.

Inputs (download yourself):
  1. Kaggle dataset "Football Data from Transfermarkt" (davidcariboo/player-scores):
     players.csv and player_valuations.csv  ->  put in data/raw/transfermarkt/full/
  2. Transfer records from https://github.com/eordo/transfermarkt-data
     (clone it)                              ->  pass its folder as the first argument

Outputs (data/raw/transfermarkt/):
  player_valuations_2014_2017.csv  valuations dated Jun 2014 - Jun 2017
  players_2014_2017.csv            players who have at least one of those valuations
  transfers_summer_2016.csv        every transfer in the 2016 summer window, all leagues

Usage:  python src/prepare_transfermarkt.py path/to/transfermarkt-data
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TM = ROOT / "data" / "raw" / "transfermarkt"
FULL = TM / "full"


def main(transfers_repo: Path) -> None:
    pv = pd.read_csv(FULL / "player_valuations.csv", parse_dates=["date"])
    pv = pv[(pv["date"] >= "2014-06-01") & (pv["date"] <= "2017-06-30")]
    pv.to_csv(TM / "player_valuations_2014_2017.csv", index=False)

    players = pd.read_csv(FULL / "players.csv")
    keep = ["player_id", "name", "first_name", "last_name", "date_of_birth", "country_of_citizenship",
            "position", "sub_position", "foot", "height_in_cm", "url"]
    players[players["player_id"].isin(pv["player_id"])][keep].to_csv(TM / "players_2014_2017.csv", index=False)

    frames = [pd.read_csv(f) for f in sorted(transfers_repo.glob("*/2016.csv"))]
    tr = pd.concat(frames, ignore_index=True)
    tr = tr[tr["window"] == "summer"]
    tr.to_csv(TM / "transfers_summer_2016.csv", index=False)
    print(f"valuations {len(pv):,} | players {players['player_id'].isin(pv['player_id']).sum():,} | transfers {len(tr):,}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
