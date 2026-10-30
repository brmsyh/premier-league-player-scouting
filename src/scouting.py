"""
Shared helpers for the scouting notebooks and the Streamlit app.

    from src.scouting import load_players, SimilarityModel, find_replacements
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PLAYERS_CSV = ROOT / "data" / "processed" / "players_pl1516.csv"
MODEL_JSON = ROOT / "models" / "similarity_model.json"

# feature key -> (label, metric group)
METRICS = {
    "np_goals_p90":            ("Non-penalty goals", "Attack"),
    "npxg_p90":                ("npxG", "Attack"),
    "np_shots_p90":            ("Shots", "Attack"),
    "box_touches_p90":         ("Touches in box", "Attack"),
    "xa_p90":                  ("xA", "Creation"),
    "key_passes_p90":          ("Key passes", "Creation"),
    "box_passes_p90":          ("Passes into box", "Creation"),
    "dribbles_completed_p90":  ("Successful dribbles", "Creation"),
    "progressive_passes_p90":  ("Progressive passes", "Progression"),
    "progressive_carries_p90": ("Progressive carries", "Progression"),
    "pass_completion_pct":     ("Pass completion %", "Progression"),
    "final_third_passes_p90":  ("Passes into final third", "Progression"),
    "tackles_interceptions_p90": ("Tackles + interceptions", "Defending"),
    "pressures_p90":           ("Pressures", "Defending"),
    "recoveries_p90":          ("Ball recoveries", "Defending"),
    "aerials_won_p90":         ("Aerial duels won", "Defending"),
}
FEATURES = list(METRICS)

POSITION_NAMES = {"CB": "Centre-back", "FB": "Full-back", "CM": "Central midfielder",
                  "AM": "Attacking midfielder / winger", "FW": "Forward"}

# metrics that define each role (used for the role score)
ROLE_METRICS = {
    "FW": ["np_goals_p90", "npxg_p90", "np_shots_p90", "box_touches_p90", "xa_p90"],
    "AM": ["npxg_p90", "xa_p90", "key_passes_p90", "box_passes_p90", "dribbles_completed_p90", "progressive_carries_p90"],
    "CM": ["progressive_passes_p90", "pass_completion_pct", "final_third_passes_p90",
           "tackles_interceptions_p90", "recoveries_p90", "pressures_p90"],
    "FB": ["progressive_passes_p90", "progressive_carries_p90", "box_passes_p90",
           "tackles_interceptions_p90", "recoveries_p90", "final_third_passes_p90"],
    "CB": ["tackles_interceptions_p90", "aerials_won_p90", "recoveries_p90", "pass_completion_pct", "progressive_passes_p90"],
}


def add_per90(season: pd.DataFrame) -> pd.DataFrame:
    """Season totals -> the 16 model features (per 90 minutes, plus pass completion)."""
    df = season.copy()
    n90 = df["minutes"] / 90
    per90 = {
        "np_goals_p90": "np_goals", "npxg_p90": "npxg", "np_shots_p90": "np_shots",
        "box_touches_p90": "box_touches", "xa_p90": "xa", "key_passes_p90": "key_passes",
        "box_passes_p90": "box_passes", "dribbles_completed_p90": "dribbles_completed",
        "progressive_passes_p90": "progressive_passes", "progressive_carries_p90": "progressive_carries",
        "final_third_passes_p90": "final_third_passes", "pressures_p90": "pressures",
        "recoveries_p90": "recoveries", "aerials_won_p90": "aerials_won",
    }
    for new, col in per90.items():
        df[new] = df[col] / n90
    df["tackles_interceptions_p90"] = (df["tackles_won"] + df["interceptions"]) / n90
    df["pass_completion_pct"] = 100 * df["passes_completed"] / df["passes"].clip(lower=1)
    return df


def add_percentiles(df: pd.DataFrame) -> pd.DataFrame:
    """Percentile (0-100) of every feature within the player's position group, plus the role score."""
    out = df.copy()
    pct = out.groupby("position_group")[FEATURES].rank(pct=True) * 100
    for f in FEATURES:
        out[f"pct_{f}"] = pct[f].round(0)
    out["role_score"] = [
        round(np.mean([out.at[i, f"pct_{f}"] for f in ROLE_METRICS[g]]), 1)
        for i, g in zip(out.index, out["position_group"])
    ]
    return out


class SimilarityModel:
    """Cosine similarity on z-scored per-90 features.

    Fitted means and standard deviations are stored, so a new player (or another season)
    can be projected into the same space with `transform`.
    """

    def __init__(self, features: list[str] = FEATURES, weights: dict | None = None):
        self.features = list(features)
        self.weights = weights or {}

    def fit(self, df: pd.DataFrame) -> "SimilarityModel":
        X = df[self.features].to_numpy(float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        Z = (df[self.features].to_numpy(float) - self.mean_) / self.std_
        w = np.array([self.weights.get(f, 1.0) for f in self.features])
        Z = Z * np.sqrt(w)
        norms = np.linalg.norm(Z, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return Z / norms

    def similarity_matrix(self, a: pd.DataFrame, b: pd.DataFrame | None = None) -> np.ndarray:
        A = self.transform(a)
        B = A if b is None else self.transform(b)
        return A @ B.T

    def to_json(self, path: Path = MODEL_JSON) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({
            "method": "cosine similarity on z-scored per-90 features",
            "features": self.features,
            "mean": dict(zip(self.features, np.round(self.mean_, 6).tolist())),
            "std": dict(zip(self.features, np.round(self.std_, 6).tolist())),
            "weights": self.weights,
        }, indent=2))

    @classmethod
    def from_json(cls, path: Path = MODEL_JSON) -> "SimilarityModel":
        cfg = json.loads(Path(path).read_text())
        m = cls(cfg["features"], cfg.get("weights") or {})
        m.mean_ = np.array([cfg["mean"][f] for f in m.features])
        m.std_ = np.array([cfg["std"][f] for f in m.features])
        return m


def load_players(path: Path = PLAYERS_CSV) -> pd.DataFrame:
    return pd.read_csv(path)


def find_replacements(players: pd.DataFrame, target: str, model: SimilarityModel | None = None, *,
                      same_position: bool = True, exclude_teammates: bool = True,
                      max_age: int | None = None, max_value_m: float | None = None,
                      top_n: int = 10) -> pd.DataFrame:
    """Rank the players whose statistical profile is closest to `target`.

    max_value_m filters on end-of-season market value (EUR million).
    """
    if model is None:
        model = SimilarityModel().fit(players)
    idx = players.index[players["player"] == target]
    if len(idx) == 0:
        raise ValueError(f"Player not found: {target!r}")
    t = players.loc[idx[0]]
    sim = model.similarity_matrix(players.loc[[idx[0]]], players)[0]
    out = players.assign(similarity=np.round(sim * 100, 1)).drop(index=idx[0])
    if same_position:
        out = out[out["position_group"] == t["position_group"]]
    if exclude_teammates:
        out = out[out["team"] != t["team"]]
    if max_age is not None:
        out = out[out["age"] <= max_age]
    if max_value_m is not None:
        out = out[out["value_eur_m"] <= max_value_m]
    cols = ["player", "team", "position_group", "age", "value_eur_m", "role_score", "similarity",
            "moved_summer_2016_to", "fee_summer_2016_eur_m"]
    return out.sort_values("similarity", ascending=False)[cols].head(top_n).reset_index(drop=True)
