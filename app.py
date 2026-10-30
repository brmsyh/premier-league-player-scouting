"""
Premier League Player Scouting (Streamlit)
StatsBomb Open Data + Transfermarkt · Premier League 2015/16

Run locally:  streamlit run app.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import streamlit as st

from src.scouting import FEATURES, METRICS, POSITION_NAMES, SimilarityModel, find_replacements

ROOT = Path(__file__).parent
IMG = ROOT / "images"
BLUE, ORANGE, GRAY, INK, MUTED = "#2a78d6", "#eb6834", "#b8b6ae", "#0b0b0b", "#52514e"

st.set_page_config(page_title="Premier League Player Scouting", page_icon="⚽", layout="wide")
plt.rcParams.update({
    "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "axes.edgecolor": "#d7d5cd",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ecebe6",
    "font.size": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "text.color": INK,
    "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
})


@st.cache_data
def get_players() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "processed" / "players_pl1516.csv")


@st.cache_resource
def get_model() -> SimilarityModel:
    return SimilarityModel.from_json(ROOT / "models" / "similarity_model.json")


players = get_players()
model = get_model()
names = sorted(players["player"])


def money(v) -> str:
    return "–" if pd.isna(v) else f"€{v:g}m"


def radar(names_colors):
    labels = [METRICS[f][0] for f in FEATURES]
    angles = np.linspace(0, 2 * np.pi, len(FEATURES), endpoint=False).tolist()
    fig = plt.figure(figsize=(6.2, 6.2))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    for name, color in names_colors:
        vals = players.loc[players.player == name, [f"pct_{f}" for f in FEATURES]].iloc[0].tolist()
        ax.plot(angles + angles[:1], vals + vals[:1], color=color, lw=2, label=name)
        ax.fill(angles + angles[:1], vals + vals[:1], color=color, alpha=0.12)
    ax.set_xticks(angles, labels, fontsize=8.5, color=MUTED)
    ax.tick_params(axis="x", pad=10)
    ax.set_ylim(0, 100)
    ax.set_yticks([25, 50, 75, 100], ["25", "50", "75", "100"], fontsize=7, color=MUTED)
    ax.set_rlabel_position(360 / len(FEATURES) / 2)
    ax.spines["polar"].set_color("#d7d5cd")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2, frameon=False)
    fig.tight_layout()
    return fig


page = st.sidebar.radio("Navigation", ["Overview", "Find a replacement", "Value vs performance", "Player stats"])
st.sidebar.markdown("---")
st.sidebar.caption("Data: StatsBomb Open Data (events, 380 matches) and Transfermarkt (ages, market values). "
                   "Outfield players with 900+ league minutes.")

# ------------------------------------------------------------------ overview
if page == "Overview":
    st.title("⚽ Who can replace him?")
    st.markdown(
        "A recruitment tool for the **2015/16 Premier League**. Pick a player your club is about to lose and the app "
        "ranks every outfield regular from other clubs by **how similar their playing style is**, then filters the "
        "list by **age** and **market value**. Scouts then watch the shortlist on video, so data narrows the search "
        "instead of replacing it."
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Matches parsed", "380")
    c2.metric("Players compared", f"{len(players)}")
    c3.metric("Metrics per player", f"{len(FEATURES)}")
    c4.metric("Self-recognition (top 5)", "71%", help="Share of players found among their own 5 closest matches "
              "when comparing first-half and second-half season profiles (random: 2%). See notebook 03.")
    st.subheader("The model got two real 2016 transfers right")
    a, b = st.columns(2)
    with a:
        st.markdown("**Kanté → Gueye.** Chelsea paid €35.8m for N'Golo Kanté. The model's closest match from another "
                    "club was Idrissa Gueye (95% similar, valued €9m). Everton signed Gueye for €8.5m that summer.")
        st.image(str(IMG / "07_kante_vs_gueye_radar.png"), width=440)
    with b:
        st.markdown("**Stones → Williams.** Everton sold John Stones to Manchester City for €55.6m and signed Ashley "
                    "Williams for €14m. Williams is on the model's top-5 list for Stones under a €15m budget.")
        st.image(str(IMG / "06_method_comparison.png"), width=520)
    st.markdown(
        "**How it works:** 16 per-90 metrics (attack, creation, progression, defending) from StatsBomb event data → "
        "z-score standardisation → cosine similarity, searching within the target's position group. Validated by "
        "checking that each player is recognised from a different half of the season."
    )

# ------------------------------------------------------------------ replacement finder
elif page == "Find a replacement":
    st.title("🔎 Find a replacement")
    c1, c2, c3, c4 = st.columns([2, 1, 1, 1])
    with c1:
        target = st.selectbox("Player to replace", names, index=names.index("N'Golo Kanté"))
    with c2:
        max_age = st.selectbox("Maximum age", ["Any", 21, 23, 25, 28], index=0)
    with c3:
        max_val = st.selectbox("Maximum value", ["Any", 5, 10, 20, 40], index=0,
                               format_func=lambda v: v if v == "Any" else f"€{v}m")
    with c4:
        same_pos = st.checkbox("Same position only", value=True)
        hide_mates = st.checkbox("Hide teammates", value=True)

    t = players.loc[players.player == target].iloc[0]
    st.caption(f"{t.team} · {POSITION_NAMES[t.position_group]} · age {t.age} · {money(t.value_eur_m)} "
               f"(Aug 2015: {money(t.value_aug2015_eur_m)}) · {int(t.minutes):,} minutes · role score {t.role_score:.0f}")

    shortlist = find_replacements(players, target, model, same_position=same_pos, exclude_teammates=hide_mates,
                                  max_age=None if max_age == "Any" else max_age,
                                  max_value_m=None if max_val == "Any" else max_val, top_n=10)
    if shortlist.empty:
        st.warning("No player matches these filters. Raise the maximum age or value.")
    else:
        left, right = st.columns([3, 2])
        with left:
            view = shortlist.assign(
                position=shortlist.position_group.map(POSITION_NAMES),
                value=shortlist.value_eur_m.map(money),
                moved_2016=[f"{to} ({money(fee)})" if isinstance(to, str) else "" for to, fee in
                            zip(shortlist.moved_summer_2016_to, shortlist.fee_summer_2016_eur_m)],
            )[["player", "team", "position", "age", "value", "similarity", "role_score", "moved_2016"]]
            st.dataframe(view, hide_index=True, width="stretch",
                         column_config={"similarity": st.column_config.ProgressColumn("Similarity %", min_value=0, max_value=100, format="%.0f"),
                                        "role_score": st.column_config.NumberColumn("Role score", format="%.0f"),
                                        "moved_2016": st.column_config.TextColumn("Real move, summer 2016")})
            st.download_button("Download shortlist (CSV)", shortlist.to_csv(index=False).encode(),
                               file_name=f"shortlist_{target.replace(' ', '_')}.csv", mime="text/csv")
        with right:
            compare = st.selectbox("Compare on the radar", shortlist.player.tolist())
            st.pyplot(radar([(target, BLUE), (compare, ORANGE)]))
            st.caption("Percentile within the player's position group.")

# ------------------------------------------------------------------ value vs performance
elif page == "Value vs performance":
    st.title("💶 Value vs performance")
    pos = st.radio("Position", list(POSITION_NAMES), format_func=POSITION_NAMES.get, horizontal=True, index=2)
    max_age = st.slider("Maximum age", 18, 36, 36)
    s = players[(players.position_group == pos) & (players.age <= max_age)]
    med_v, med_s = players.loc[players.position_group == pos, "value_eur_m"].median(), \
        players.loc[players.position_group == pos, "role_score"].median()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axvspan(0.5, med_v, ymin=med_s / 100, ymax=1, color="#e3efe7", zorder=0)
    ax.text(0.55, 97, "cheaper and better than the median", fontsize=8.5, color="#1f6b43", va="top")
    ax.scatter(s.value_eur_m, s.role_score, s=30, color=BLUE, alpha=0.75, zorder=2)
    for k, (_, r) in enumerate(s[(s.value_eur_m <= med_v) & (s.role_score >= med_s)].nlargest(4, "role_score").iterrows()):
        ax.annotate(r.player, (r.value_eur_m, r.role_score), xytext=(6, 4 if k % 2 == 0 else -11),
                    textcoords="offset points", fontsize=8)
    ax.set_xscale("log"); ax.set_xlim(0.5, 80); ax.set_ylim(0, 100)
    ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"€{v:g}m"))
    ax.set_xlabel("Market value, end of 2015/16 (log scale)"); ax.set_ylabel("Role score (0–100)")
    ax.set_title(f"{POSITION_NAMES[pos]}s: {len(s)} players")
    st.pyplot(fig)
    st.markdown("**Bargains:** above-median role score at below-median value.")
    bargains = s[(s.value_eur_m <= med_v) & (s.role_score >= med_s)].sort_values("role_score", ascending=False)
    st.dataframe(bargains[["player", "team", "age", "value_eur_m", "value_aug2015_eur_m", "role_score"]],
                 hide_index=True, width="stretch")

# ------------------------------------------------------------------ stats table
else:
    st.title("📋 Player stats")
    st.markdown("Per-90 metrics and percentiles (within position group) for all 300 players.")
    c1, c2 = st.columns([1, 2])
    with c1:
        pos = st.multiselect("Position", list(POSITION_NAMES), default=list(POSITION_NAMES), format_func=POSITION_NAMES.get)
    with c2:
        team = st.multiselect("Club", sorted(players.team.unique()))
    s = players[players.position_group.isin(pos)]
    if team:
        s = s[s.team.isin(team)]
    show = ["player", "team", "position_group", "age", "minutes", "value_eur_m", "role_score"] + FEATURES
    st.dataframe(s[show].round(2).rename(columns={f: METRICS[f][0] for f in FEATURES}), hide_index=True, width="stretch")
    st.download_button("Download table (CSV)", s[show].to_csv(index=False).encode(), file_name="players_pl1516.csv",
                       mime="text/csv")
