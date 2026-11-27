# ⚽ Player Injuries & Team Performance Dashboard

**Mathematics for AI-II · Summative Assessment · Scenario 1 (FootLens Analytics)**

| | |
|---|---|
| **Student** | `<YOUR FULL NAME>` |
| **Candidate Reg. No.** | `<YOUR REG NUMBER>` |
| **CRS / Course** | Artificial Intelligence / Mathematics for AI-II |
| **School** | `<YOUR SCHOOL NAME>` |
| **🔴 Live dashboard** | `<PASTE YOUR STREAMLIT CLOUD LINK HERE>` |

![Dashboard overview](screenshots/overview.png)

## 1. Project overview
FootLens Analytics wants to know **how player injuries change a club's results** so technical directors can plan
training load, rotation and squad depth. This interactive Streamlit dashboard connects injuries to goal difference,
points per game and player ratings *before, during and after* each absence.

**Five business questions answered**
1. Which injuries led to the biggest team performance drop?
2. What was the team's win/loss record during a player's absence?
3. How did individual players perform after recovery?
4. Are there specific months or clubs with frequent injury clusters?
5. Which clubs suffer most due to injuries?

**Our own additional questions**
6. Does the team suffer more when the injured player was in good form beforehand?
7. Does a longer layoff mean a worse comeback?
8. (Bonus) Does player age predict how badly a team suffers?

## 2. Key features
- **5 required interactive Plotly visuals**: bar (top-10 injuries by performance drop), line (player rating timeline, pick any player/injury), heatmap (month × club), scatter (age vs drop index with trendline), leaderboard (comeback players).
- **Deep Dive tab**: W/D/L record before/during/after, clubs hit hardest, most-injured players, player-level before/during/after table, `pivot_table` pre/post comparison, recovery statistics and **hypothesis tests** (paired t-test, Pearson correlation) with plain-English interpretation.
- **Live research-question answers** that update with the sidebar filters (season, club, position, age).
- **Auto-generated headline insights** and recommended actions for technical directors.
- **Transparent cleaning log** + downloadable cleaned CSV.

## 3. Data preprocessing & feature engineering
- Column names standardised to snake_case; unclear ones renamed (`name → player`, `team_name → club`, `date_of_injury → injury_start`); stray whitespace trimmed (e.g. `'Defensive Midfielder '`).
- Dates in **two mixed formats** (`Nov 9, 2019` and `Nov 21,2020`) parsed with a custom regex parser; **3 typo years repaired** (e.g. `Mar 7, 0202`) and 3 players still injured (`Present`) excluded.
- Ratings such as `6.1(S)` (substitute appearances) cleaned to numbers; **139 free-text injury labels grouped into 19 categories**.
- Dates converted with `pd.to_datetime`; rows with invalid dates or negative durations removed; duplicates dropped.
- Non-numeric entries (e.g. `N.A.`) coerced to NaN; impossible ratings (≤0 or >10) nulled.
- Missing `age`/`fifa_rating` imputed with the player's own median; **match ratings are never imputed** (`nanmean` is used instead).
- Engineered: `days_injured`, `rating_before/after/change`, `gd_before/during/after`, points-per-game by phase,
  **`perf_drop_index = GD before injury − GD during absence`**, `ppg_drop`, `comeback_status`.

## 4. Integration details
| Layer | Tooling |
|---|---|
| Data & stats | `pandas`, `numpy`, `scipy` (groupby/agg, pivot_table, crosstab, describe, t-tests, Pearson r) |
| Visuals | `plotly.express`, `plotly.graph_objects` |
| App/UI | `streamlit` (tabs, sidebar filters, `st.cache_data`) |
| Hosting | Streamlit Community Cloud ← GitHub |

Data flow: `CSV → load_raw() → clean_data() → sidebar filters → tabs/visuals`. Results are cached so filters respond instantly.

## 5. Deployment instructions
**Run locally**
```bash
pip install -r requirements.txt
streamlit run app.py
```
**Deploy on Streamlit Cloud**
1. Push this repo to GitHub (`app.py`, `requirements.txt`, `data/`, `README.md`).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **Deploy an app** → connect GitHub.
3. Select the repo, branch `main`, main file `app.py` → **Deploy**.
4. Paste the live URL at the top of this README.

## 6. Repository structure
```
├── app.py                  # dashboard code
├── requirements.txt
├── README.md
├── docs/METHODOLOGY.md      # definitions, formulas, tests
├── .streamlit/config.toml  # theme
├── data/player_injuries_impact.csv
└── screenshots/            # dashboard screenshots
```

## 7. Key findings (full dataset, 652 cleaned injury records · 224 players · 8 clubs · 2019/20–2023/24)
- **Injuries cluster in winter:** December (95), January (73) and November (70) are the peak months. Newcastle (119), Everton (103) and Man United (101) logged the most injuries; Newcastle also lost the most player-days (5,426).
- **Hamstring injuries dominate** (119 cases, 18%). Hamstring, knee, ankle, calf and groin problems make up **52%** of all injuries, matching epidemiology research that reports these as the main football injuries.
- **The overall effect on results is small and not statistically significant:** average team goal difference falls by only 0.09 per match while a player is out (paired t-test, p = 0.21). Win rate moves from 41.0% before to 38.7% during the absence.
- **The clearest real effect is player form:** when a *high-form* player is injured, team goal difference falls by **+0.52** per match, versus **−0.25** for a *low-form* player (Pearson r = +0.21, p < 0.001). Injuries cost most when the player was performing well.
- **Impact depends on the injury type:** head/concussion (+0.65 GD, n=13), back/neck (+0.40, n=18), thigh/muscle (+0.34, n=56) and calf (+0.33, n=50) show the biggest team drops. Small samples mean these need caution.
- **Age does not predict the damage** (Pearson r = +0.03, p = 0.42), and neither does injury length (r = 0.00). Layoff length also does not predict comeback quality (r = −0.02, p = 0.69).
- **Comebacks are mixed:** 29.5% of returns improved by 0.3+ rating points, 29.9% declined and 40.6% were stable. Biggest improvers: Moise Kean (+2.4), Bruno Fernandes (+1.5), Phil Jones (+1.3).

## 8. Limitations
Only 3 matches are tracked per phase, ratings are missing for many matches, fixture difficulty is not controlled, and
injury severity is proxied by days out and injury type. Findings show association, not causation.

## 9. Methodology
See [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) for definitions, formulas and statistical tests.

## 10. References
1. *Injuries affect team performance negatively in professional football: an 11-year follow-up of the UEFA Champions League injury study*, British Journal of Sports Medicine, 2013.
2. Pu et al., *Football Player Injury Full-Cycle Management and Monitoring System Based on Blockchain and Machine Learning Algorithm*, International Journal of Computational Intelligence Systems 16(1), 2023.
3. *Epidemiology of injuries in male professional and amateur football*, PubMed Central PMC10488230.
