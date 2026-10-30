"""
Turn StatsBomb event data into one row per player per match.

Input : data/raw/statsbomb/  (run src/download_statsbomb.py first)
Output: data/processed/player_match_stats.csv

Each row holds the minutes a player was on the pitch (from lineup position spells,
so substitutions and position changes are exact), the minutes spent in each
position group, and raw counts of the on-ball actions used later as features.

Usage:  python src/build_player_match_stats.py
"""
import json
import math
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "statsbomb"
OUT = ROOT / "data" / "processed" / "player_match_stats.csv"
COMPETITION_ID, SEASON_ID = 2, 27

# StatsBomb position id -> position group
POS_GROUP = {1: "GK", 2: "FB", 6: "FB", 7: "FB", 8: "FB",
             3: "CB", 4: "CB", 5: "CB",
             9: "CM", 10: "CM", 11: "CM", 13: "CM", 14: "CM", 15: "CM",
             12: "AM", 16: "AM", 17: "AM", 18: "AM", 19: "AM", 20: "AM", 21: "AM",
             22: "FW", 23: "FW", 24: "FW", 25: "FW"}
GROUPS = ["GK", "FB", "CB", "CM", "AM", "FW"]
GOAL = (120.0, 40.0)                       # centre of the goal being attacked (StatsBomb pitch 120x80)
SET_PIECES = {"Corner", "Free Kick", "Goal Kick", "Kick Off"}
WON = {"Won", "Success", "Success In Play", "Success Out"}


def mmss(s: str) -> float:
    m, sec = s.split(":")
    return int(m) + int(sec) / 60


def dist_to_goal(p) -> float:
    return math.hypot(GOAL[0] - p[0], GOAL[1] - p[1])


def in_box(p) -> bool:
    return p[0] >= 102 and 18 <= p[1] <= 62


def is_progressive(start, end) -> bool:
    """Moves the ball at least 25% closer to goal and ends beyond the 40% line."""
    return dist_to_goal(end) <= 0.75 * dist_to_goal(start) and end[0] >= 48


def process_match(match: dict) -> list[dict]:
    mid = match["match_id"]
    events = json.loads((RAW / "events" / f"{mid}.json").read_text(encoding="utf-8"))
    lineups = json.loads((RAW / "lineups" / f"{mid}.json").read_text(encoding="utf-8"))

    match_end = max(e["minute"] + e["second"] / 60 for e in events if e["type"]["name"] == "Half End")
    stats = defaultdict(lambda: defaultdict(float))
    info = {}

    # minutes from position spells
    for team in lineups:
        for p in team["lineup"]:
            if not p["positions"]:
                continue                    # unused substitute
            pid = p["player_id"]
            info[pid] = {"player": p["player_nickname"] or p["player_name"], "team": team["team_name"],
                         "country": (p.get("country") or {}).get("name")}
            for pos in p["positions"]:
                start = mmss(pos["from"])
                end = mmss(pos["to"]) if pos["to"] else match_end
                g = POS_GROUP.get(pos["position_id"], "CM")
                stats[pid]["minutes"] += max(0.0, end - start)
                stats[pid][f"min_{g}"] += max(0.0, end - start)

    # xA: xG of the (non-penalty) shot each key pass led to
    xg_by_key_pass = {e["shot"]["key_pass_id"]: e["shot"]["statsbomb_xg"]
                      for e in events
                      if e["type"]["name"] == "Shot" and e["shot"].get("key_pass_id")
                      and e["shot"]["type"]["name"] != "Penalty"}

    for e in events:
        if "player" not in e or e["player"]["id"] not in info:
            continue
        s = stats[e["player"]["id"]]
        t, loc = e["type"]["name"], e.get("location")

        if t == "Shot":
            shot = e["shot"]
            goal = shot["outcome"]["name"] == "Goal"
            if shot["type"]["name"] == "Penalty":
                s["pens_taken"] += 1
                s["pen_goals"] += goal
            else:
                s["np_shots"] += 1
                s["np_goals"] += goal
                s["npxg"] += shot["statsbomb_xg"]
                s["shots_on_target"] += shot["outcome"]["name"] in ("Goal", "Saved", "Saved To Post")
        elif t == "Pass":
            p = e["pass"]
            ptype = p.get("type", {}).get("name")
            if ptype == "Throw-in":
                continue
            complete = "outcome" not in p
            end = p["end_location"]
            s["passes"] += 1
            s["passes_completed"] += complete
            s["xa"] += xg_by_key_pass.get(e["id"], 0.0)
            s["key_passes"] += bool(p.get("shot_assist") or p.get("goal_assist"))
            s["assists"] += bool(p.get("goal_assist"))
            if complete and ptype not in SET_PIECES:
                s["progressive_passes"] += is_progressive(loc, end)
                s["final_third_passes"] += loc[0] < 80 <= end[0]
                s["box_passes"] += in_box(end) and not in_box(loc)
                s["crosses_completed"] += bool(p.get("cross"))
        elif t == "Carry":
            end = e["carry"]["end_location"]
            moved = math.hypot(end[0] - loc[0], end[1] - loc[1])
            s["progressive_carries"] += is_progressive(loc, end) and moved >= 5
            s["box_carries"] += in_box(end) and not in_box(loc)
        elif t == "Dribble":
            s["dribbles_attempted"] += 1
            s["dribbles_completed"] += e["dribble"]["outcome"]["name"] == "Complete"
        elif t == "Ball Receipt*":
            if "ball_receipt" not in e and loc and in_box(loc):
                s["box_touches"] += 1
        elif t == "Duel":
            d = e["duel"]
            if d["type"]["name"] == "Tackle":
                s["tackles_attempted"] += 1
                s["tackles_won"] += d.get("outcome", {}).get("name") in WON
            elif d["type"]["name"] == "Aerial Lost":
                s["aerials_lost"] += 1
        elif t == "Interception":
            s["interceptions"] += e["interception"]["outcome"]["name"] in WON
        elif t == "Pressure":
            s["pressures"] += 1
            s["final_third_pressures"] += loc[0] >= 80
        elif t == "Ball Recovery":
            s["recoveries"] += not e.get("ball_recovery", {}).get("recovery_failure", False)
        elif t == "Clearance":
            s["clearances"] += 1
        elif t == "Block":
            s["blocks"] += 1
        elif t == "Dispossessed":
            s["dispossessed"] += 1
        elif t == "Miscontrol":
            s["miscontrols"] += 1
        elif t == "Foul Won":
            s["fouls_won"] += 1
        for k in ("pass", "shot", "clearance", "miscontrol"):
            if isinstance(e.get(k), dict) and e[k].get("aerial_won"):
                s["aerials_won"] += 1

    rows = []
    for pid, s in stats.items():
        rows.append({"match_id": mid, "match_date": match["match_date"], "player_id": pid,
                     **info[pid], **{k: round(v, 4) for k, v in s.items()}})
    return rows


def main() -> None:
    matches = json.loads((RAW / "matches" / str(COMPETITION_ID) / f"{SEASON_ID}.json").read_text(encoding="utf-8"))
    with Pool() as pool:
        rows = [r for chunk in pool.imap_unordered(process_match, matches) for r in chunk]
    df = pd.DataFrame(rows)
    count_cols = [c for c in df.columns if c not in ("match_id", "match_date", "player_id", "player", "team", "country")]
    df[count_cols] = df[count_cols].fillna(0)
    for g in GROUPS:                      # make sure every position-minute column exists
        if f"min_{g}" not in df:
            df[f"min_{g}"] = 0.0
    df = df.sort_values(["match_date", "match_id", "team", "player"]).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"{len(matches)} matches -> {len(df):,} player-match rows, {df.player_id.nunique()} players -> {OUT}")


if __name__ == "__main__":
    main()
