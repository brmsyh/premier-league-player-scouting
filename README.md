# ⚽ Premier League Player Scouting: Who Can Replace Him?

Finding, **for any departing player**, the players from other clubs who play the same way, then filtering them by age and market value, so a recruitment team starts the transfer window with a priced shortlist instead of a blank page.

> **Data:** real, public data. StatsBomb Open Data event data for all 380 matches of the 2015/16 Premier League, plus Transfermarkt dates of birth, market valuations and transfer records.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue) ![pandas](https://img.shields.io/badge/pandas-event%20data-150458) [![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://premier-league-player-scouting.streamlit.app/)

🔗 **Live app:** https://premier-league-player-scouting.streamlit.app/

---

## 1. Problem

Every summer, clubs lose key players and must replace them fast, usually with less money than the buying club paid. Scouts can watch only a few dozen players closely, so the first question is where to look. A recruitment team asked three questions:

1. Which players, out of every outfield regular in the league, **play like the player we are losing**?
2. Which of them fit our **age profile** and **budget**?
3. Can we **trust** a similarity score that has no "correct answer" to check against?

The 2015/16 season is a useful test case: Leicester won the title with cheap players, several of them were sold in summer 2016, and the model's suggestions can be compared with what clubs actually did.

## 2. Results at a glance

| | |
|---|---|
| Matches parsed | **380** (every match of the season, ~1.1 GB of event JSON) |
| Players compared | **300** outfield players with ≥900 league minutes |
| Features | **16** per-90 metrics in 4 groups: attack, creation, progression, defending |
| Model | Cosine similarity on z-scored features, within position group |
| Validation | Each player is found among his own **5 closest matches 71%** of the time when comparing first-half and second-half season profiles (**random: 2%**) |
| Real-world check | The model's top match for **N'Golo Kanté** (sold for €35.8m) was **Idrissa Gueye**, whom Everton signed for **€8.5m** that summer. Everton also replaced **John Stones** (€55.6m) with **Ashley Williams** (€14m), who is on Stones's top-5 list under a €15m budget |

<p align="center"><img src="images/07_kante_vs_gueye_radar.png" width="460"></p>

**Key insights**

- **Position defines style:** forwards get into chances worth 0.32 npxG per 90 against 0.05 for centre-backs; central midfielders press 19 times per 90, centre-backs 8. Players are only compared within their position group.
- **Ball progression is the most personal skill:** removing the four progression metrics cuts self-recognition by 17 points, more than any other group.
- **Market value follows output only loosely** for central midfielders and full-backs (Spearman ρ ≈ 0.4), against ≈ 0.6 for forwards and attacking midfielders. That is where bargains hide: Harry Arter, Àngel Rangel and Jan Kirchhoff all score 70+ on their role for €1.5m.
- **Timing is money:** Leicester's 13 regulars went from €57.5m to €114m in one season. Kanté rose from €4.5m to €20m before being sold for €35.8m.
- **Goals are noisy:** Agüero scored 6.2 goals above his npxG and Mahrez 5.5, while Mitrović scored 3.3 below. The model uses npxG and shots, not just goals.

<p align="center"><img src="images/06_method_comparison.png" width="620"></p>

## 3. Project workflow: from raw events to app

```
StatsBomb events (JSON) ──► player-match table ──► 01 preparation ──► 02 EDA ──► 03 similarity model ──► 04 inference ──► Streamlit app
Transfermarkt (CSV)    ──────────────────────────┘
```

| Step | File | What happens |
|---|---|---|
| Download | [`src/download_statsbomb.py`](src/download_statsbomb.py) | Downloads 380 matches of events and lineups (~1.1 GB, not stored in the repo) |
| Events → table | [`src/build_player_match_stats.py`](src/build_player_match_stats.py) | Parses every event in parallel into one row per player per match: exact minutes from lineup position spells, shots and xG, xA from key passes, progressive passes and carries, pressures, duels, recoveries |
| Preparation | [`01_data_preparation.ipynb`](notebooks/01_data_preparation.ipynb) | Checks minutes and goals against the official season record; season totals; 900-minute filter; 16 per-90 features; **cross-source name matching verified by club** (all 300 matched); age, end-of-season and August 2015 values; real summer 2016 transfers; percentiles; half-season tables for validation |
| EDA | [`02_eda.ipynb`](notebooks/02_eda.ipynb) | Style by position, metric correlation, goals vs xG, Leicester's value surge, value vs performance per position, and the modelling decisions each finding leads to |
| Model | [`03_similarity_model.ipynb`](notebooks/03_similarity_model.ipynb) | Self-identification test across season halves; 5 methods compared (raw cosine, Euclidean, z-score cosine, PCA, same-position); ablation by metric group; final model saved |
| Inference | [`04_scouting_inference.ipynb`](notebooks/04_scouting_inference.ipynb) | Plain-language scouting requests turned into filtered shortlists; batch export; projecting a new player into the model space |
| App | [`app.py`](app.py) | Overview, replacement finder with age/value filters and radar comparison, value vs performance chart, full stats table |

### Method comparison (self-identification test, 242 players)

| Method | Top-1 | Top-5 | Median rank |
|---|---|---|---|
| **Cosine, z-scores, same position** (chosen) | **35.5%** | **70.7%** | **2.5** |
| Euclidean, z-scores | 31.4% | 63.2% | 3 |
| Cosine, z-scores | 31.8% | 61.6% | 3 |
| Cosine, PCA (7 components, 90% variance) | 25.2% | 57.0% | 4 |
| Cosine, raw features | 21.5% | 44.2% | 8 |
| Random | 0.4% | 2.1% | 121.5 |

### From request to shortlist

| Request | Filters | Top suggestions |
|---|---|---|
| "Kanté is leaving, find midfielders who do his job" | same position, other clubs | Gueye (95%, €9m), Cork (89%, €4m), Capoue (88%, €9m) |
| "A Vardy-type striker, 25 or younger" | max age 25 | Lukaku (94%, €40m), Kane (92%, €40m), Mitrović (87%, €14m), Wickham (78%, €6m) |
| "Replace Mahrez on €10m or less" | max value €10m | Townsend (91%, €9m), Redmond (89%, €7.5m), Stanislas (88%, €4m) |

## 4. Data dictionary (`data/processed/players_pl1516.csv`)

| Column | Description |
|---|---|
| `player_id`, `player`, `team`, `country` | StatsBomb id and name; club where the player spent most minutes |
| `position_group` | CB centre-back · FB full-back/wing-back · CM central midfield · AM attacking midfield/winger · FW forward |
| `age` | Age on 1 January 2016 |
| `apps`, `minutes` | League appearances and minutes (from lineup position spells) |
| `np_goals`, `pen_goals`, `assists` | Season totals |
| `value_eur_m`, `value_month` | Last Transfermarkt valuation of the season (EUR million) and its month |
| `value_aug2015_eur_m` | Valuation before the season started |
| `moved_summer_2016_to`, `fee_summer_2016_eur_m`, `loan_summer_2016` | Real transfer in the 2016 summer window (not a model input) |
| `*_p90` | Per-90 features: non-penalty goals, npxG, shots, touches in box, xA, key passes, passes into box, successful dribbles, progressive passes, progressive carries, passes into final third, tackles + interceptions, pressures, ball recoveries, aerial duels won |
| `pass_completion_pct` | Completed passes / attempted (throw-ins excluded) |
| `pct_*` | Percentile of each feature within the position group (0–100) |
| `role_score` | Mean percentile over the metrics that define the position (see `ROLE_METRICS` in `src/scouting.py`) |
| `tm_id`, `tm_name`, `match_rule` | Transfermarkt id, name and the rule used to match it |

**Definitions:** a pass or carry is *progressive* if it moves the ball at least 25% closer to goal and ends beyond 40% of the pitch length. *xA* is the xG of the non-penalty shot a pass led to.

## 5. Repository structure

```
├── app.py                                   # Streamlit app
├── dashboard/index.html                     # stand-alone interactive dashboard (open in a browser)
├── data/
│   ├── raw/
│   │   ├── statsbomb/                       # downloaded by src/download_statsbomb.py (git-ignored)
│   │   └── transfermarkt/                   # players, valuations 2014-17, summer-2016 transfers
│   ├── processed/
│   │   ├── player_match_stats.csv           # one row per player per match (10,469 rows)
│   │   ├── players_pl1516.csv               # final table, 300 players (output of notebook 01)
│   │   ├── players_pl1516_halves.csv        # first/second half-season profiles for validation
│   │   └── similar_players_top10.csv        # 10 closest same-position players for everyone
│   └── sample/shortlists_summer_2016.csv    # example output of notebook 04
├── images/                                  # charts used in README and app
├── models/similarity_model.json             # fitted means, standard deviations, feature list
├── notebooks/
│   ├── 01_data_preparation.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_similarity_model.ipynb
│   └── 04_scouting_inference.ipynb
├── src/
│   ├── download_statsbomb.py                # raw event download
│   ├── build_player_match_stats.py          # events -> player-match table
│   ├── prepare_transfermarkt.py             # full Transfermarkt files -> subsets in data/raw
│   └── scouting.py                          # features, similarity model, find_replacements()
└── requirements.txt
```

## 6. How to run

```bash
git clone https://github.com/brmsyh/premier-league-player-scouting.git
cd premier-league-player-scouting
pip install -r requirements.txt

streamlit run app.py                          # works straight away with the processed data

# optional: rebuild everything from raw events
python src/download_statsbomb.py              # ~1.1 GB
python src/build_player_match_stats.py
# then run notebooks 01 → 04 in order (from the notebooks/ folder)
```

## 7. Limitations & next steps

- **One season, one league.** A single season's form can be noise. Next: add more leagues and seasons and weight recent seasons more.
- **Event data only.** Off-ball movement and positioning are invisible. Next: add StatsBomb 360 freeze-frames or tracking data where available.
- **Equal weights.** All 16 metrics count equally; a high-pressing club cares more about pressures. The model already accepts metric weights (`SimilarityModel(weights=...)`); the next step is exposing them in the app.
- **Market value ≠ fee.** Transfermarkt values are estimates (Kanté: €20m value, €35.8m fee). Next: model fees from value, age, contract length and selling club.
- **No league-strength adjustment**, which matters once players from other leagues are added.

## 8. Tech stack

Python · pandas · NumPy · Matplotlib · multiprocessing · Streamlit · StatsBomb event data · Transfermarkt

## 9. Data credits

- [StatsBomb Open Data](https://github.com/statsbomb/open-data): event and lineup data, used under the StatsBomb Open Data terms.
- [Football Data from Transfermarkt](https://github.com/dcaribou/transfermarkt-datasets) (Kaggle: davidcariboo/player-scores): players and market valuations.
- [eordo/transfermarkt-data](https://github.com/eordo/transfermarkt-data): transfer records.

---

**Author:** Yunido Baheramsyah · Data Analyst / Data Scientist · [GitHub @brmsyh](https://github.com/brmsyh)
