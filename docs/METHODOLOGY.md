# Methodology

## 1. Data
`player_injuries_impact.csv` — 656 injury records for 8 Premier League clubs, seasons 2019/20–2023/24. Each row holds
the player, injury, dates, and for the **3 matches before**, **3 matches missed** and **3 matches after** the injury: result,
goal difference (GD) and (before/after only) the player's match rating.

## 2. Cleaning decisions
| Problem found | Treatment | Why |
|---|---|---|
| Two date formats (`Nov 9, 2019`, `Nov 21,2020`) | Custom regex parser | pandas' auto-parser misreads the no-space style |
| Typo years (`Mar 7, 0202`, `Jan 21, 2019`) | Keep month/day, pick the year giving a 0–366 day absence | Recovers valid records instead of deleting them |
| Return date `Present` | Exclude | Player not yet recovered, so no after-injury data |
| Ratings like `6.1(S)` | Strip suffix, keep number | `(S)` marks a substitute appearance; the rating is valid |
| `N.A.` strings | NaN | Genuinely missing; not imputed |
| Trailing spaces in `Position` | `str.strip()` | Prevents duplicate categories |
| 139 free-text injury labels | 19 categories via ordered regex rules; multi-injury labels → "Multiple injuries" | Makes injury comparisons meaningful |
| Duplicates | Drop on (player, injury, start date) | Avoids double counting |
| Missing `age` / `fifa_rating` | Player's own median | Descriptive attributes only |
| Missing ratings / GD | **Not imputed**; averages use observed matches | Avoids inventing performance data |

## 3. Engineered measures
- `days_injured` = return date − injury date.
- `rating_before`, `rating_after` = mean rating over observed matches; `rating_change` = after − before.
- `gd_before`, `gd_during`, `gd_after` = mean goal difference in each phase.
- `ppg_*` = points per game (win 3, draw 1, loss 0) in each phase.
- **Team Performance Drop Index** = `gd_before − gd_during`. Positive means the team did worse without the player.
  Using each team's own previous matches as the baseline controls for team strength.
- `comeback_status`: *Improved* (change ≥ +0.3), *Declined* (≤ −0.3), otherwise *Stable*.

## 4. Statistical tests (α = 0.05)
| Test | Question | Result (full data) |
|---|---|---|
| Paired t-test | Is GD lower during the absence than before? | +0.09 GD/match, p = 0.21 (not significant) |
| Pearson r | Age vs performance drop | r = +0.03, p = 0.42 |
| Pearson r | Days injured vs performance drop | r = 0.00, p = 0.99 |
| Pearson r | Player's pre-injury form vs performance drop | r = +0.21, p < 0.001 (significant) |
| Pearson r | Days injured vs rating change after return | r = −0.02, p = 0.69 |
| One-sample t-test | Is mean rating change after return ≠ 0? | −0.01, p = 0.77 |

## 5. Interpretation and limits
- Across all injuries the average effect is small and not statistically significant; the signal lies in **which** player is
  absent (in-form players cost the team most) and in specific injury types, where samples are small.
- Only three matches are tracked per phase, ratings are often missing, and fixture difficulty is not controlled.
- Results show association, not causation.
