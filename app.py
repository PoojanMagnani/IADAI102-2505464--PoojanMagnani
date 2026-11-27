"""
FootLens Analytics - Player Injuries & Team Performance Dashboard
=================================================================
Scenario 1 | Mathematics for AI-II | Summative Assessment

Architecture (top to bottom)
  1. Constants & config
  2. Data layer        : load -> standardise -> parse dates -> repair -> coerce -> engineer features
  3. Analytics layer   : reusable summary / statistics functions
  4. Chart layer       : functions that return Plotly figures (one per visual)
  5. UI layer          : one render_* function per dashboard tab
  6. main()            : sidebar filters + tab routing

Run locally:  streamlit run app.py
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

# ==========================================================================
# 1. CONSTANTS & CONFIG
# ==========================================================================
DATA_PATH = Path("data/player_injuries_impact.csv")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTH_NUM = {m.lower(): i + 1 for i, m in enumerate(MONTHS)}
RESULT_POINTS = {"win": 3, "draw": 1, "lose": 0}
MISSING_TOKENS = ["N.A.", "N.A", "NA", "n/a", "", "nan"]

CORE_COLUMNS = {  # normalised raw column -> readable name
    "name": "player", "team_name": "club", "position": "position", "age": "age",
    "season": "season", "fifa_rating": "fifa_rating", "injury": "injury_label",
    "date_of_injury": "injury_start", "date_of_return": "injury_end",
}
REQUIRED = ["player", "club", "injury_label", "injury_start", "injury_end"]

# Ordered rules: first match wins. Collapses ~139 free-text labels into readable categories.
INJURY_RULES = [
    ("Illness / COVID", r"\b(ill|coronavirus|covid|virus|quarantine|infection|cold|fever|tonsillitis|bronchitis|malaria|shingles|depression|appendectomy)\b"),
    ("Unknown / Fitness", r"\b(unknown|fitness)\b"),
    ("Head / Concussion", r"(head|concussion|facial|nose|cheekbone)"),
    ("Fracture / Bone", r"(broken|fracture|hairline|stress reaction|bone)"),
    ("Knock / Bruise", r"(knock|bruise|dead leg)"),
    ("Achilles / Tendon", r"(achilles|archilles|tendon)"),
    ("Ligament / Cruciate", r"(cruciate|ligament|meniscus)"),
    ("Hamstring", r"hamstring"),
    ("Knee", r"knee"),
    ("Ankle", r"ankle"),
    ("Calf", r"calf"),
    ("Groin / Adductor", r"(groin|adductor|pubic)"),
    ("Thigh / Muscle", r"(thigh|muscle|muscular|abdominal)"),
    ("Hip", r"\bhip\b"),
    ("Back / Neck", r"(back|neck|\back)"),
    ("Foot / Toe", r"(foot|toe|metatarsal)"),
    ("Upper body", r"(shoulder|arm|hand|elbow|chest|rib)"),
    ("Leg / Shin", r"(leg|shin|fibula)"),
]

REFERENCES = [
    ("Injuries affect team performance negatively in professional football: an 11-year follow-up of the UEFA "
     "Champions League injury study", "British Journal of Sports Medicine, 2013",
     "https://bjsm.bmj.com/content/early/2013/05/02/bjsports-2013-092215.full.pdf"),
    ("Football Player Injury Full-Cycle Management and Monitoring System Based on Blockchain and Machine Learning "
     "Algorithm (Pu et al.)", "International Journal of Computational Intelligence Systems 16(1), 2023",
     "https://link.springer.com/article/10.1007/s44196-023-00217-6"),
    ("Epidemiology of injuries in male professional and amateur football (systematic review)",
     "PubMed Central, PMC10488230", "https://pmc.ncbi.nlm.nih.gov/articles/PMC10488230"),
]

st.set_page_config(page_title="FootLens | Injury Impact Dashboard", page_icon="⚽",
                   layout="wide", initial_sidebar_state="expanded")


# ==========================================================================
# 2. DATA LAYER
# ==========================================================================
def _norm(col: str) -> str:
    """'Team Name' -> 'team_name'."""
    return re.sub(r"[^a-z0-9]+", "_", col.strip().lower()).strip("_")


def phase_cols(df: pd.DataFrame, phase: str, kind: str) -> list[str]:
    """Columns such as match1_before_injury_player_rating for phase in {before, missed, after}."""
    pat = re.compile(rf"^match\d+_{phase}_(?:injury_|match_)?{kind}$")
    return sorted(c for c in df.columns if pat.match(c))


def parse_date_parts(series: pd.Series) -> pd.DataFrame:
    """Robustly parse strings like 'Nov 9, 2019' AND 'Nov 21,2020' (no space) into month/day/year.
    pandas' automatic parser silently mangles the second style, so we parse with a regex."""
    pat = re.compile(r"^\s*([A-Za-z]{3,})\.?\s+(\d{1,2})\s*,?\s*(\d{4})\s*$")
    out = []
    for v in series.astype(str):
        m = pat.match(v)
        out.append((MONTH_NUM.get(m.group(1)[:3].lower()), int(m.group(2)), int(m.group(3))) if m else (np.nan,) * 3)
    parts = pd.DataFrame(out, columns=["m", "d", "y"], index=series.index)
    parts.loc[parts["y"] < 1900, "y"] = np.nan  # typo years such as 0202
    return parts


def _to_ts(parts: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(pd.DataFrame({"year": parts["y"], "month": parts["m"], "day": parts["d"]}), errors="coerce")


def repair_return_date(start: pd.Timestamp, end_parts: pd.Series) -> pd.Timestamp:
    """If the return date has a typo year or falls before the injury, keep its month/day and choose the
    year (injury year or next year) that gives a plausible 0-366 day absence."""
    if pd.isna(end_parts["m"]) or pd.isna(start):
        return pd.NaT
    for yr in (start.year, start.year + 1):
        try:
            cand = pd.Timestamp(year=yr, month=int(end_parts["m"]), day=int(end_parts["d"]))
        except ValueError:
            continue
        if 0 <= (cand - start).days <= 366:
            return cand
    return pd.NaT


def categorise_injury(label: str) -> str:
    """Map a free-text injury label to a clean category."""
    t = str(label).lower().strip()
    if re.search(r"(\band\b|&|,)", t):
        return "Multiple injuries"
    for name, pattern in INJURY_RULES:
        if re.search(pattern, t):
            return name
    return "Other"


@st.cache_data(show_spinner="Loading dataset...")
def load_raw(file_bytes: bytes | None):
    """Priority: uploaded file > data/player_injuries_impact.csv."""
    if file_bytes is not None:
        import io
        return pd.read_csv(io.BytesIO(file_bytes), dtype=str), "uploaded file"
    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH, dtype=str), "repository dataset"
    return None, "none"


@st.cache_data(show_spinner="Cleaning data & engineering features...")
def clean_data(raw: pd.DataFrame):
    """Full cleaning pipeline. Returns (clean_df, log_lines)."""
    log = []
    df = raw.copy()
    df.columns = [_norm(c) for c in df.columns]
    n_raw = len(df)
    log.append(f"Loaded **{n_raw:,} rows × {df.shape[1]} columns**; standardised headers to snake_case.")

    df = df.rename(columns=CORE_COLUMNS)
    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        return None, [f"Missing required columns {missing_cols}. Found: {list(df.columns)[:12]}..."]
    log.append("Renamed unclear columns (`name→player`, `team_name→club`, `injury→injury_label`, "
               "`date_of_injury→injury_start`, `date_of_return→injury_end`).")

    # --- text tidy-up -----------------------------------------------------
    df = df.replace({tok: np.nan for tok in MISSING_TOKENS})
    for c in ["player", "club", "position", "injury_label", "season"]:
        df[c] = df[c].astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    n_pos = df["position"].nunique()
    df["position"] = df["position"].fillna("Unknown")
    df["injury_label"] = df["injury_label"].fillna("Unknown injury")
    df["injury_category"] = df["injury_label"].map(categorise_injury)
    log.append(f"Trimmed stray whitespace (e.g. `'Defensive Midfielder '` → one position; {n_pos} unique positions after trim). "
               f"Grouped **{df['injury_label'].nunique()} free-text injury labels** into "
               f"**{df['injury_category'].nunique()} categories** with ordered regex rules.")

    # --- dates (the dataset mixes 'Nov 9, 2019' and 'Nov 21,2020') ---------
    sp, ep = parse_date_parts(df["injury_start"]), parse_date_parts(df["injury_end"])
    df["injury_start"], df["injury_end"] = _to_ts(sp), _to_ts(ep)
    ongoing = df["injury_end"].isna() & ep["m"].isna()                 # 'Present'
    invalid = (df["injury_end"] < df["injury_start"]) | (df["injury_end"].isna() & ep["m"].notna())
    fixed = 0
    for i in df.index[invalid]:
        new = repair_return_date(df.at[i, "injury_start"], ep.loc[i])
        if pd.notna(new):
            df.at[i, "injury_end"] = new
            fixed += 1
    n0 = len(df)
    df = df[~ongoing.reindex(df.index).fillna(False)]
    n_ongoing = n0 - len(df)
    n0 = len(df)
    df = df.dropna(subset=["player", "club", "injury_start", "injury_end"])
    df = df[df["injury_end"] >= df["injury_start"]]
    log.append(f"Parsed dates with a custom regex parser (mixed formats). **Repaired {fixed}** return dates with typo years "
               f"(e.g. `Mar 7, 0202`); dropped **{n_ongoing}** players still injured ('Present') and "
               f"**{n0 - len(df)}** rows with unrecoverable dates.")

    # --- numeric coercion -------------------------------------------------
    rating_cols = phase_cols(df, "before", "player_rating") + phase_cols(df, "after", "player_rating")
    gd_cols = [c for ph in ("before", "missed", "after") for c in phase_cols(df, ph, "gd")]
    for c in rating_cols:  # '6.1(S)' = came on as a substitute -> keep the number
        df[c] = pd.to_numeric(df[c].astype("string").str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")
    for c in gd_cols + ["age", "fifa_rating"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in rating_cols + gd_cols + ["age", "fifa_rating"]:
        df[c] = df[c].astype("float64")          # plain floats (NaN, not pd.NA) keep numpy/plotly happy
    for c in rating_cols:
        df.loc[(df[c] <= 0) | (df[c] > 10), c] = np.nan
    log.append(f"Converted **{len(rating_cols) + len(gd_cols) + 2} columns** to numeric. Ratings like `6.1(S)` (substitute "
               f"appearances) were stripped to numbers; `N.A.` became NaN. Ratings outside (0, 10] set to NaN.")

    n0 = len(df)
    df = df.drop_duplicates(subset=["player", "injury_label", "injury_start"])
    log.append(f"Dropped **{n0 - len(df)}** duplicate injury records.")

    # --- imputation (descriptive attributes only) --------------------------
    for c in ["age", "fifa_rating"]:
        df[c] = df.groupby("player")[c].transform(lambda s: s.fillna(s.median()))
        df[c] = df[c].fillna(df[c].median())
    df["season"] = df["season"].fillna("Unknown")
    log.append("Imputed missing `age`/`fifa_rating` with the player's own median. Match ratings & GDs are **not** imputed; "
               "means use only observed matches (`skipna`), so no invented data enters the analysis.")

    # --- feature engineering ----------------------------------------------
    df["days_injured"] = (df["injury_end"] - df["injury_start"]).dt.days
    df["injury_month"] = df["injury_start"].dt.month.map(lambda m: MONTHS[m - 1])
    df["rating_before"] = df[phase_cols(df, "before", "player_rating")].mean(axis=1)
    df["rating_after"] = df[phase_cols(df, "after", "player_rating")].mean(axis=1)
    df["rating_change"] = df["rating_after"] - df["rating_before"]
    df["gd_before"] = df[phase_cols(df, "before", "gd")].mean(axis=1)
    df["gd_during"] = df[phase_cols(df, "missed", "gd")].mean(axis=1)
    df["gd_after"] = df[phase_cols(df, "after", "gd")].mean(axis=1)
    for ph in ("before", "missed", "after"):
        name = "during" if ph == "missed" else ph
        pts = df[phase_cols(df, ph, "result")].apply(lambda s: s.astype("string").str.lower().str.strip().map(RESULT_POINTS))
        df[f"ppg_{name}"] = pts.mean(axis=1)
        df[f"wins_{name}"] = (pts == 3).sum(axis=1)
        df[f"draws_{name}"] = (pts == 1).sum(axis=1)
        df[f"losses_{name}"] = (pts == 0).sum(axis=1)
    df["perf_drop_index"] = df["gd_before"] - df["gd_during"]   # >0 means the team got worse without the player
    df["ppg_drop"] = df["ppg_before"] - df["ppg_during"]
    df["comeback_status"] = pd.cut(df["rating_change"], [-np.inf, -0.3, 0.3, np.inf],
                                   labels=["Declined", "Stable", "Improved"]).astype("string")
    for c in ["player", "club", "position", "injury_label", "season"]:
        df[c] = df[c].astype(str)
    log.append("Engineered: `days_injured`, `injury_category`, `injury_month`, `rating_before/after/change`, "
               "`gd_before/during/after`, points-per-game and W/D/L per phase, **`perf_drop_index` "
               "(GD before − GD during absence)**, `ppg_drop`, `comeback_status` (±0.3 rating).")
    log.append(f"✅ Final dataset: **{len(df):,} injury records** from {n_raw:,} raw rows · "
               f"**{df['player'].nunique()} players** · **{df['club'].nunique()} clubs** · "
               f"{df['injury_start'].min():%b %Y} → {df['injury_start'].max():%b %Y}.")
    return df.reset_index(drop=True), log


# ==========================================================================
# 3. ANALYTICS LAYER
# ==========================================================================
def injury_impact_table(df: pd.DataFrame, by: str, min_cases: int) -> pd.DataFrame:
    t = (df.groupby(by).agg(cases=("player", "size"), avg_drop=("perf_drop_index", "mean"),
                            avg_ppg_drop=("ppg_drop", "mean"), avg_rating_change=("rating_change", "mean"),
                            avg_days=("days_injured", "mean")).reset_index())
    return t[t["cases"] >= min_cases].dropna(subset=["avg_drop"]).sort_values("avg_drop", ascending=False)


def wdl_percentages(df: pd.DataFrame) -> pd.DataFrame:
    wdl = pd.DataFrame({ph: [df[f"wins_{ph}"].sum(), df[f"draws_{ph}"].sum(), df[f"losses_{ph}"].sum()]
                        for ph in ("before", "during", "after")}, index=["Win", "Draw", "Loss"])
    return (wdl / wdl.sum() * 100).round(1)


def player_phase_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Group by player: team form & player rating before / during / after injuries."""
    return (df.groupby("player").agg(club=("club", "first"), injuries=("injury_label", "size"),
                                     days_out=("days_injured", "sum"),
                                     gd_before=("gd_before", "mean"), gd_during=("gd_during", "mean"),
                                     gd_after=("gd_after", "mean"),
                                     rating_before=("rating_before", "mean"), rating_after=("rating_after", "mean"))
            .assign(rating_change=lambda t: t["rating_after"] - t["rating_before"]).round(2)
            .sort_values("injuries", ascending=False))


def comeback_leaderboard(df: pd.DataFrame, top_n: int) -> pd.DataFrame:
    lb = (df.groupby(["player", "club"]).agg(injuries=("injury_label", "size"), rating_before=("rating_before", "mean"),
                                             rating_after=("rating_after", "mean"), avg_days_out=("days_injured", "mean"))
          .reset_index())
    lb["improvement"] = lb["rating_after"] - lb["rating_before"]
    lb = lb.dropna(subset=["improvement"]).sort_values("improvement", ascending=False).head(top_n)
    lb.insert(0, "rank", range(1, len(lb) + 1))
    return lb


def form_tercile_table(df: pd.DataFrame) -> pd.DataFrame:
    """Team performance drop split by the injured player's pre-injury form (rating) into thirds."""
    d = df.dropna(subset=["rating_before", "perf_drop_index"]).copy()
    if len(d) < 9:
        return pd.DataFrame()
    d["form"] = pd.qcut(d["rating_before"].rank(method="first"), 3, labels=["Low form", "Medium form", "High form"])
    g = d.groupby("form", observed=True).agg(avg_drop=("perf_drop_index", "mean"), sd=("perf_drop_index", "std"),
                                            cases=("perf_drop_index", "size"), avg_rating=("rating_before", "mean")).reset_index()
    g["ci95"] = 1.96 * g["sd"] / np.sqrt(g["cases"])
    return g


def fmt_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def statistical_tests(df: pd.DataFrame) -> list[dict]:
    """Hypothesis tests used in the Deep Dive tab."""
    rows = []
    paired = df[["gd_before", "gd_during"]].dropna()
    if len(paired) > 2:
        t, p = stats.ttest_rel(paired["gd_before"], paired["gd_during"])
        rows.append({"Test": "Paired t-test: team GD before vs during absence", "n": len(paired),
                     "Statistic": f"t = {t:.2f}", "p-value": p,
                     "Mean difference": f"{(paired['gd_before'] - paired['gd_during']).mean():+.2f} GD/match"})
    pairs = [("age", "perf_drop_index", "Pearson r: age vs performance drop"),
             ("days_injured", "perf_drop_index", "Pearson r: days injured vs performance drop"),
             ("rating_before", "perf_drop_index", "Pearson r: player's pre-injury form vs performance drop"),
             ("days_injured", "rating_change", "Pearson r: days injured vs rating change after return")]
    for x, y, label in pairs:
        sub = df[[x, y]].dropna()
        if len(sub) > 2 and sub[x].nunique() > 1:
            r, p = stats.pearsonr(sub[x], sub[y])
            rows.append({"Test": label, "n": len(sub), "Statistic": f"r = {r:+.3f}", "p-value": p, "Mean difference": "—"})
    rc = df["rating_change"].dropna()
    if len(rc) > 2:
        t, p = stats.ttest_1samp(rc, 0)
        rows.append({"Test": "One-sample t-test: rating change after return vs 0", "n": len(rc),
                     "Statistic": f"t = {t:.2f}", "p-value": p, "Mean difference": f"{rc.mean():+.2f} rating pts"})
    return rows


# ==========================================================================
# 4. CHART LAYER
# ==========================================================================
def fig_top_injuries(tbl: pd.DataFrame, label: str) -> go.Figure:
    top = tbl.head(10).sort_values("avg_drop")
    fig = px.bar(top, x="avg_drop", y=label, orientation="h", color="avg_drop", color_continuous_scale="Reds",
                 text=top["avg_drop"].round(2), hover_data={"cases": True, "avg_days": ":.0f", "avg_ppg_drop": ":.2f"},
                 labels={"avg_drop": "Avg goal-difference drop per match", label: "Injury"})
    fig.update_layout(coloraxis_showscale=False, height=430, margin=dict(l=10, r=10, t=10, b=10))
    return fig


def fig_player_timeline(ep: pd.Series, df: pd.DataFrame) -> go.Figure:
    b = sorted(phase_cols(df, "before", "player_rating"), reverse=True)    # match3 -> match1 (oldest -> newest)
    a = sorted(phase_cols(df, "after", "player_rating"))                   # match1 -> match3
    labels = [f"Before M{c.split('_')[0][5:]}" for c in b] + [f"After M{c.split('_')[0][5:]}" for c in a]
    vals = [float(ep[c]) if pd.notna(ep[c]) else np.nan for c in b + a]
    fig = go.Figure(go.Scatter(x=labels, y=vals, mode="lines+markers+text", connectgaps=True, name="Player rating",
                               text=[f"{v:.1f}" if pd.notna(v) else "" for v in vals], textposition="top center",
                               line=dict(width=3, color="#1f77b4")))
    fig.add_vline(x=len(b) - 0.5, line_dash="dash", line_color="crimson",
                  annotation_text=f"Injury · out {int(ep['days_injured'])} days", annotation_position="top")
    lo = np.nanmin(vals) if not np.all(np.isnan(vals)) else 4.0
    if np.all(np.isnan(vals)):
        fig.add_annotation(text="No match ratings recorded for this injury episode", showarrow=False,
                           xref="paper", yref="paper", x=0.5, y=0.5)
    fig.update_layout(height=380, yaxis_title="Match rating", yaxis=dict(range=[max(0, lo - 1), 10]),
                      margin=dict(l=10, r=10, t=30, b=10))
    return fig


def fig_injury_heatmap(df: pd.DataFrame) -> go.Figure:
    ct = pd.crosstab(df["club"], df["injury_month"]).reindex(columns=MONTHS, fill_value=0)
    ct = ct.loc[ct.sum(axis=1).sort_values(ascending=False).index]
    fig = px.imshow(ct, text_auto=True, aspect="auto", color_continuous_scale="YlOrRd",
                    labels=dict(x="Month of injury", y="Club", color="Injuries"))
    fig.update_layout(height=max(380, 34 * len(ct) + 120), margin=dict(l=10, r=10, t=10, b=10))
    return fig


def fig_age_scatter(df: pd.DataFrame) -> go.Figure:
    sc = df.dropna(subset=["age", "perf_drop_index"])
    fig = px.scatter(sc, x="age", y="perf_drop_index", color="position", size=sc["days_injured"].clip(lower=1),
                     hover_name="player", hover_data=["club", "injury_label", "days_injured"], opacity=0.7,
                     labels={"perf_drop_index": "Team performance drop index", "age": "Age"})
    if len(sc) > 2 and sc["age"].nunique() > 1:
        k, b = np.polyfit(sc["age"], sc["perf_drop_index"], 1)
        xs = np.array([sc["age"].min(), sc["age"].max()])
        fig.add_trace(go.Scatter(x=xs, y=k * xs + b, mode="lines", name=f"Trend (slope {k:+.3f}/yr)",
                                 line=dict(color="black", dash="dash")))
    fig.update_layout(height=470, margin=dict(l=10, r=10, t=10, b=10))
    return fig


def fig_form_drop(g: pd.DataFrame) -> go.Figure:
    fig = px.bar(g, x="form", y="avg_drop", error_y="ci95", color="avg_drop", color_continuous_scale="Reds",
                 text=g["avg_drop"].round(2), hover_data={"cases": True, "avg_rating": ":.2f"},
                 labels={"avg_drop": "Avg team GD drop (±95% CI)", "form": "Injured player's form before injury"})
    fig.update_layout(coloraxis_showscale=False, height=380, margin=dict(l=10, r=10, t=10, b=10))
    return fig


def fig_wdl(pct: pd.DataFrame) -> go.Figure:
    d = pct.T.reset_index().rename(columns={"index": "Phase"})
    fig = px.bar(d, x="Phase", y=["Win", "Draw", "Loss"], barmode="stack", text_auto=".1f",
                 color_discrete_map={"Win": "#2ca02c", "Draw": "#bcbd22", "Loss": "#d62728"}, labels={"value": "% of matches"})
    fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
    return fig


def fig_club_burden(df: pd.DataFrame) -> go.Figure:
    t = (df.groupby("club").agg(injuries=("player", "size"), days_lost=("days_injured", "sum"),
                                avg_drop=("perf_drop_index", "mean")).reset_index().sort_values("days_lost"))
    fig = px.bar(t, x="days_lost", y="club", orientation="h", color="avg_drop", color_continuous_scale="RdYlGn_r",
                 hover_data=["injuries"], labels={"days_lost": "Player-days lost", "avg_drop": "Avg GD drop"})
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10))
    return fig


# ==========================================================================
# 5. UI LAYER
# ==========================================================================
def render_overview(df: pd.DataFrame, min_cases: int):
    c = st.columns(5)
    c[0].metric("Injury records", f"{len(df):,}")
    c[1].metric("Players affected", df["player"].nunique())
    c[2].metric("Avg. days out", f"{df['days_injured'].mean():.0f}")
    c[3].metric("Team GD drop (avg)", f"{df['perf_drop_index'].mean():+.2f}",
                help="Goal difference per match BEFORE injury minus DURING the absence. Positive = team got worse.")
    c[4].metric("Points/game drop", f"{df['ppg_drop'].mean():+.2f}",
                help="Points per game before injury minus points per game while the player was absent.")

    cat = injury_impact_table(df, "injury_category", min_cases)
    by_club = df["club"].value_counts()
    comeback = df.groupby("player")["rating_change"].mean().dropna().sort_values(ascending=False)
    wdl = wdl_percentages(df)
    st.subheader("Headline insights")
    if not cat.empty:
        w = cat.iloc[0]
        st.markdown(f"- **{w['injury_category']}** injuries hurt teams most: GD falls by **{w['avg_drop']:+.2f}** per match "
                    f"during the absence (n={int(w['cases'])}).")
    st.markdown(f"- **{by_club.index[0]}** logged the most injuries (**{by_club.iloc[0]}**).")
    st.markdown(f"- Win rate falls from **{wdl.loc['Win', 'before']:.1f}%** before the injury to "
                f"**{wdl.loc['Win', 'during']:.1f}%** during the absence.")
    if len(comeback):
        st.markdown(f"- Strongest comeback: **{comeback.index[0]}** (rating {comeback.iloc[0]:+.2f} after return).")
    top_share = df["injury_category"].isin(["Hamstring", "Knee", "Ankle", "Groin / Adductor", "Calf"]).mean() * 100
    st.markdown(f"- Hamstring, knee, ankle, calf and groin problems account for **{top_share:.0f}%** of injuries here, "
                "consistent with the epidemiology literature (see *Research Questions → Sources*).")
    tests = statistical_tests(df)
    if tests:
        p = tests[0]["p-value"]
        verdict = ("is **statistically significant**" if p < 0.05 else
                   "is **not statistically significant** at the 5% level")
        st.info(f"**Reading the evidence carefully:** across all injuries, the change in team goal difference while a player "
                f"is out {verdict} (paired t-test, {fmt_p(p)}). Average effects are small because many absences involve "
                "fringe players, easy fixtures or short knocks. The useful signal is in *which* injuries, positions and clubs "
                "show larger drops, and category samples can be small, so check `cases` before acting.")
    form = next((t for t in tests if "pre-injury form" in t["Test"]), None)
    if form is not None:
        sig = form["p-value"] < 0.05
        st.markdown(f"**Where the effect is real:** the team's drop grows with how well the injured player was playing before the injury "
                    f"({form['Statistic']}, {fmt_p(form['p-value'])}, {'significant' if sig else 'not significant'}). "
                    "Losing an in-form player hurts; losing a fringe player barely registers.")
    st.subheader("Recommended actions for technical directors")
    st.markdown(
        "1. **Protect cover for in-form key players** — the team drop is largest when a player in good form is out, so keep a ready replacement at those positions.\n"
        "2. **Plan rotation around injury-cluster months** (heatmap) to cut load before the riskiest periods.\n"
        "3. **Phase returns** — players whose rating dips after recovery need managed minutes, not instant starts.")


def render_core_visuals(df: pd.DataFrame, min_cases: int):
    # ---- Visual 1: bar ----------------------------------------------------
    st.subheader("1 · Top 10 injuries with the highest team performance drop")
    mode = st.radio("Group injuries by", ["Category (cleaned)", "Exact label (raw)"], horizontal=True)
    label = "injury_category" if mode.startswith("Category") else "injury_label"
    tbl = injury_impact_table(df, label, min_cases)
    if tbl.empty:
        st.info("Not enough cases per injury. Lower the minimum cases slider in the sidebar.")
    else:
        st.plotly_chart(fig_top_injuries(tbl, label), width="stretch")
        st.caption("Drop = team GD per match before the injury − GD while the player was absent. Higher = bigger damage.")
        st.markdown("**Top 5 highest-impact injuries**")
        st.dataframe(tbl.head(5).rename(columns={label: "injury"}), hide_index=True, width="stretch", column_config={
            "avg_drop": st.column_config.NumberColumn("Avg GD drop", format="%.2f"),
            "avg_ppg_drop": st.column_config.NumberColumn("Avg PPG drop", format="%.2f"),
            "avg_rating_change": st.column_config.NumberColumn("Avg rating change", format="%+.2f"),
            "avg_days": st.column_config.NumberColumn("Avg days out", format="%.0f")})

    # ---- Visual 2: line ----------------------------------------------------
    st.subheader("2 · Player performance timeline (before vs after injury)")
    c1, c2 = st.columns(2)
    player = c1.selectbox("Player", sorted(df["player"].unique()))
    eps = df[df["player"] == player].sort_values("injury_start")
    labels = [f"{r.injury_label} · {r.injury_start:%d %b %Y}" for r in eps.itertuples()]
    ep = eps.iloc[labels.index(c2.selectbox("Injury episode", labels))]
    st.plotly_chart(fig_player_timeline(ep, df), width="stretch")
    m = st.columns(3)
    fmt = lambda v, s="{:.2f}": s.format(v) if pd.notna(v) else "n/a"
    m[0].metric("Avg rating before", fmt(ep["rating_before"]))
    m[1].metric("Avg rating after", fmt(ep["rating_after"]))
    m[2].metric("Change", fmt(ep["rating_change"], "{:+.2f}"))

    # ---- Visual 3: heatmap ---------------------------------------------------
    st.subheader("3 · Injury frequency across months and clubs")
    st.plotly_chart(fig_injury_heatmap(df), width="stretch")
    mt = df["injury_month"].value_counts()
    st.caption(f"Peak month: **{mt.idxmax()}** ({mt.max()} injuries) · quietest: **{mt.idxmin()}** ({mt.min()}).")

    # ---- Visual 4: scatter -----------------------------------------------------
    st.subheader("4 · Player age vs team performance drop index")
    st.plotly_chart(fig_age_scatter(df), width="stretch")
    st.caption("Bubble size = days injured · dashed line = least-squares trend (numpy `polyfit`).")

    # ---- Visual 5: leaderboard ---------------------------------------------------
    st.subheader("5 · Comeback leaderboard — ranked by rating improvement")
    n = st.slider("Show top N players", 5, 30, 10)
    st.dataframe(comeback_leaderboard(df, n), hide_index=True, width="stretch", column_config={
        "rating_before": st.column_config.NumberColumn("Rating before", format="%.2f"),
        "rating_after": st.column_config.ProgressColumn("Rating after", format="%.2f", min_value=0, max_value=10),
        "improvement": st.column_config.NumberColumn("Improvement", format="%+.2f"),
        "avg_days_out": st.column_config.NumberColumn("Avg days out", format="%.0f")})


def render_deep_dive(df: pd.DataFrame):
    st.subheader("Win / draw / loss record: before vs during vs after a player's injury")
    st.plotly_chart(fig_wdl(wdl_percentages(df)), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Clubs hit hardest by injuries")
        st.plotly_chart(fig_club_burden(df), width="stretch")
    with c2:
        st.subheader("Most frequently injured players")
        st.dataframe(df.groupby("player").agg(club=("club", "first"), injuries=("injury_label", "size"),
                                              days_out=("days_injured", "sum"))
                     .sort_values(["injuries", "days_out"], ascending=False).head(12), width="stretch")

    st.subheader("Does the team suffer more when an in-form player is injured?")
    ft = form_tercile_table(df)
    if not ft.empty:
        st.plotly_chart(fig_form_drop(ft), width="stretch")
        st.caption("Injuries are split into thirds by the player's average match rating in the 3 games before the injury. "
                   "Error bars are 95% confidence intervals: bars whose intervals do not overlap differ reliably.")
    st.subheader("Players: team form & rating before / during / after (grouped by player)")
    st.dataframe(player_phase_summary(df), width="stretch")

    st.subheader("Pivot table: pre- vs post-injury performance by position")
    st.dataframe(df.pivot_table(index="position", values=["rating_before", "rating_after", "rating_change", "perf_drop_index"],
                                aggfunc="mean").round(2), width="stretch")

    st.subheader("Recovery trend statistics")
    st.dataframe(df[["days_injured", "rating_before", "rating_after", "rating_change", "perf_drop_index", "ppg_drop"]]
                 .describe().T.round(2), width="stretch")
    st.caption("Comeback split: " + " · ".join(f"{k}: {v}" for k, v in df["comeback_status"].value_counts().items()))

    st.subheader("Statistical tests (α = 0.05)")
    tests = pd.DataFrame(statistical_tests(df))
    if not tests.empty:
        tests["Significant?"] = np.where(tests["p-value"] < 0.05, "Yes", "No")
        st.dataframe(tests, hide_index=True, width="stretch",
                     column_config={"p-value": st.column_config.NumberColumn(format="%.4f")})
        st.caption("Paired t-test asks: is the team's GD truly lower while the player is out? Pearson r measures linear "
                   "association (−1 to +1). A p-value below 0.05 means the pattern is unlikely to be chance alone. "
                   "Correlation is not causation: injured players can be starters, and fixtures differ in difficulty.")


def render_questions(df: pd.DataFrame, min_cases: int):
    st.markdown("Five business questions frame the analysis. Answers are computed live from the filtered data.")
    cat = injury_impact_table(df, "injury_category", min_cases)
    wdl = wdl_percentages(df)
    with st.expander("Q1 · Which injuries led to the biggest team performance drop?", expanded=True):
        if not cat.empty:
            st.write("Top 3 categories: " + "; ".join(f"**{r.injury_category}** ({r.avg_drop:+.2f} GD, n={r.cases})"
                                                      for r in cat.head(3).itertuples()))
        st.write("Use: prioritise cover and prevention work for these injury types.")
    with st.expander("Q2 · What was the team's win/loss record during player absence?", expanded=True):
        st.write(f"Win rate **{wdl.loc['Win', 'before']:.1f}% → {wdl.loc['Win', 'during']:.1f}%**; "
                 f"loss rate **{wdl.loc['Loss', 'before']:.1f}% → {wdl.loc['Loss', 'during']:.1f}%** (before → during).")
    with st.expander("Q3 · How did individual players perform after recovery?", expanded=True):
        vc = df["comeback_status"].value_counts(normalize=True) * 100
        st.write(f"**{vc.get('Improved', 0):.0f}%** improved (≥ +0.3 rating), **{vc.get('Declined', 0):.0f}%** declined "
                 f"(≤ −0.3); mean change **{df['rating_change'].mean():+.2f}**. See the comeback leaderboard.")
    with st.expander("Q4 · Are there specific months or clubs with frequent injury clusters?", expanded=True):
        st.write(f"Peak months: **{', '.join(df['injury_month'].value_counts().index[:3])}**. "
                 f"Clubs with most cases: **{', '.join(df['club'].value_counts().index[:3])}**. See the heatmap.")
    with st.expander("Q5 · Which clubs suffer most due to injuries?", expanded=True):
        w = df.groupby("club").agg(days=("days_injured", "sum"), drop=("perf_drop_index", "mean"))
        st.write(f"Most player-days lost: **{w['days'].idxmax()}** ({int(w['days'].max()):,}). "
                 f"Largest average performance drop: **{w['drop'].idxmax()}** ({w['drop'].max():+.2f} GD).")
    st.markdown("##### Our own analytical questions (beyond the brief's suggestions)")
    ft = form_tercile_table(df)
    with st.expander("Q6 · Does the team suffer more when the injured player was in good form beforehand?", expanded=True):
        t6 = next((t for t in statistical_tests(df) if "pre-injury form" in t["Test"]), None)
        if not ft.empty and t6:
            hi, lo = ft.iloc[-1], ft.iloc[0]
            sig6 = t6["p-value"] < 0.05
            st.write(f"{'Yes.' if sig6 else 'Not reliably.'} Team GD drops by **{hi['avg_drop']:+.2f}** per match when a *high-form* "
                     f"player is out, versus **{lo['avg_drop']:+.2f}** for a *low-form* player ({t6['Statistic']}, "
                     f"{fmt_p(t6['p-value'])}). "
                     + ("This is the clearest reliable effect in the data: injuries matter most when the player was performing well. "
                        if sig6 else "The difference could be chance with this sample. ")
                     + "Caution: this shows association; high-form players may also play tougher fixtures. See the Deep Dive chart.")
        else:
            st.write("Not enough data under the current filters.")
    with st.expander("Q7 · Does a longer layoff mean a worse comeback?", expanded=True):
        t7 = next((t for t in statistical_tests(df) if "rating change after return" in t["Test"]), None)
        if t7:
            sig7 = t7["p-value"] < 0.05
            st.write(f"Layoff length vs rating change gives **{t7['Statistic']}** ({fmt_p(t7['p-value'])}): "
                     + ("a reliable link between time out and comeback quality. " if sig7 else
                        "no reliable link. A player's post-return rating does not depend on how long they were out, so managers "
                        "should judge comebacks individually, not by days missed."))
    st.info("Bonus question: does age predict how badly a team suffers? → scatter plot + Pearson test in Deep Dive.")
    with st.expander("📘 Methodology in plain English"):
        st.markdown(
            "- **Team Performance Drop Index** = average goal difference (GD) in the 3 matches *before* the injury minus the "
            "average GD in the 3 matches the player *missed*. Positive = the team did worse without him. Each team is compared "
            "with its own recent form, which controls for team quality.\n"
            "- **Rating change** = average rating in the 3 matches after return minus the 3 before.\n"
            "- **Paired t-test**: compares two measurements on the same injury (GD before vs during). A p-value under 0.05 means "
            "a difference this large would be unlikely by chance alone.\n"
            "- **Pearson r** ranges from −1 to +1 and measures straight-line association. It does not prove cause and effect.\n"
            "- **95% confidence interval**: the range likely to contain the true average; wide intervals mean small or noisy samples.\n"
            "- **Limits**: only 3 matches per phase, many missing ratings, fixture difficulty not controlled.")

    st.subheader("Background research: what sports analysts look for")
    st.markdown(
        "- **Player impact**: match rating, minutes and contribution; stars create a bigger absence effect.\n"
        "- **Team outcome**: points per game and goal difference, which are less noisy than single results.\n"
        "- **Post-recovery performance**: rating and minutes after return, a proxy for injury severity and rehab quality.\n"
        "- **Severity proxies**: days absent and injury type, since official severity grades are not in the data.\n"
        "- **Method**: the *Team Performance Drop Index* = average GD in the 3 matches before the injury minus the "
        "3 matches missed. It compares each team with its own recent form, controlling for team quality.")
    st.subheader("Sources")
    for title, venue, url in REFERENCES:
        st.markdown(f"- [{title}]({url}) — *{venue}*")
    st.caption("The 2013 UEFA study links higher injury rates to worse team performance, motivating Q1–Q2. Epidemiology "
               "reviews report that ankle/knee sprains and hamstring/groin strains dominate football injuries, which we "
               "check against this dataset in the Overview.")


def render_data(df: pd.DataFrame, raw: pd.DataFrame, log: list[str]):
    st.subheader("Cleaning & preprocessing log")
    for line in log:
        st.markdown(f"- {line}")
    st.subheader("Engineered dataset preview")
    show = ["player", "club", "position", "age", "injury_label", "injury_category", "injury_start", "injury_end",
            "days_injured", "rating_before", "rating_after", "rating_change", "gd_before", "gd_during", "perf_drop_index"]
    st.dataframe(df[show], hide_index=True, width="stretch")
    st.download_button("⬇️ Download cleaned data (CSV)", df.to_csv(index=False).encode(), "injuries_clean.csv", "text/csv")
    with st.expander("Missing / 'N.A.' values per column in the RAW file"):
        miss = raw.replace({tok: np.nan for tok in MISSING_TOKENS}).isna().sum()
        st.dataframe(miss[miss > 0].rename("missing").to_frame(), width="stretch")


# ==========================================================================
# 6. MAIN
# ==========================================================================
def main():
    st.sidebar.title("⚽ FootLens Filters")
    upload = st.sidebar.file_uploader("Upload dataset (optional)", type="csv",
                                      help="By default the app reads data/player_injuries_impact.csv")
    raw, source = load_raw(upload.getvalue() if upload else None)
    st.title("⚽ Player Injuries & Team Performance Dashboard")
    st.markdown("**FootLens Analytics · AI Research & Insights Team** — how do injuries to key players change results, "
                "and what should technical directors do about it?")
    if raw is None:
        st.info("Dataset not found. Add `data/player_injuries_impact.csv` to the repository or upload it in the sidebar.")
        st.stop()
    df_all, log = clean_data(raw)
    if df_all is None:
        st.error(log[0])
        st.stop()

    seasons = sorted(df_all["season"].unique())
    sel_seasons = st.sidebar.multiselect("Season", seasons, default=seasons)
    sel_clubs = st.sidebar.multiselect("Club", sorted(df_all["club"].unique()))
    sel_pos = st.sidebar.multiselect("Position", sorted(df_all["position"].unique()))
    lo, hi = int(df_all["age"].min()), int(df_all["age"].max())
    sel_age = st.sidebar.slider("Age range", lo, hi, (lo, hi))
    min_cases = st.sidebar.slider("Min. cases per injury (bar chart)", 1, 15, 5)

    df = df_all[df_all["season"].isin(sel_seasons) & df_all["age"].between(*sel_age)]
    if sel_clubs:
        df = df[df["club"].isin(sel_clubs)]
    if sel_pos:
        df = df[df["position"].isin(sel_pos)]
    st.sidebar.caption(f"Source: {source} · {len(df):,} of {len(df_all):,} injury records selected")
    if df.empty:
        st.info("No records match the current filters. Widen your selection in the sidebar.")
        st.stop()

    t1, t2, t3, t4, t5 = st.tabs(["📊 Overview", "🎯 Core Visuals", "🔬 Deep Dive", "❓ Research Questions", "🧹 Data & Cleaning"])
    with t1:
        render_overview(df, min_cases)
    with t2:
        render_core_visuals(df, min_cases)
    with t3:
        render_deep_dive(df)
    with t4:
        render_questions(df, min_cases)
    with t5:
        render_data(df, raw, log)
    st.divider()
    st.caption("Built with Python · pandas · NumPy · SciPy · Plotly · Streamlit | Mathematics for AI-II Summative Assessment")


main()
