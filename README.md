# Advanced Tennis Pricing Engine

My precious, flagship project. It features a fully working pricing engine for tennis based on over 75k matches.

## Why I Made It
Ever since I got interested in Data Science I wondered how odds are calculated. Now that I possesed enough knowledge it was time to put it to use. Planning to use it for real market trades once the 2027 tennis season starts.

## How It Works

### 1. Data Pipeline & Feature Engineering

- Loads historical ATP & WTA Tour matches (2013–2026) from CSV files, drops walkovers and duplicates in `clean.py`, and stores a clean Silver dataset in `matches_silver.parquet` + `DuckDB`.
- Builds **98 pre-match features** per matchup chronologically (no future leakage). It includes surface, court speed, servers/returners current form, etc.
- Keeps player form up to date on demand via `tennis-pricer sync-data`, pulling new season results and `ongoing_tourneys.csv` into `live_context.joblib` without having to retrain the ML models.

<p align="center">
  <img src="https://github-production-user-asset-6210df.s3.amazonaws.com/253278705/739794694-f3fe7718-e2d9-48c0-a023-b609a3c5530d.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAVCODYLSA53PQK4ZA%2F20261212%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Date=20261212T182502Z&X-Amz-Expires=300&X-Amz-Signature=474e9b37370a5442e7ba38363abcf1cd720b722a5090963f14555462b3396d6e&X-Amz-SignedHeaders=host&response-content-type=image%2Fpng" alt="Tennis Pricing Engine — Dashboard & Aces Markets" width="85%" />
</p>

### 2. Modeling & Fair-Value Pricing

- Trains **3 separate LightGBM models separately for ATP and WTA**, which return per-service-point probabilities: **Ace rate**, **Double Fault rate**, and **Serve Points Won (SPW)**.
- Runs a **25,000-path Monte Carlo match simulator** (`simulator.py`) to estimate how many service points each player will play.
- Combines simulated service points with predicted rates via a **Beta-Binomial** model (calibrated per surface in `structural.py`) to output one coherent set of fair lines and match totals.
- Exposed through the CLI, **FastAPI**, and **Streamlit** dashboard.

<p align="center">
  <img src="https://github-production-user-asset-6210df.s3.amazonaws.com/253278705/739795088-90292aae-da12-43de-9c34-10ec663f1629.png?X-Amz-Algorithm=AWS4-HMAC-SHA256&X-Amz-Credential=AKIAVCODYLSA53PQK4ZA%2F20261212%2Fus-east-1%2Fs3%2Faws4_request&X-Amz-Date=20261212T182510Z&X-Amz-Expires=300&X-Amz-Signature=e1cf34d66bef5c56822a10bd62de5b87aa60c36f704f5fb4dbdfe20cf109908f&X-Amz-SignedHeaders=host&response-content-type=image%2Fpng" alt="Tennis Pricing Engine — Double Faults Markets & PMF Distributions" width="85%" />
</p>

## Sources

- https://stats.tennismylife.org/tennis-match-database
- https://www.youtube.com/watch?v=zsyK__VOsic
- https://www.youtube.com/watch?v=GTaAWtuLHuo
- https://www.youtube.com/watch?v=cUqoHQDinCM
- https://www.youtube.com/watch?v=cHRdyed4-yc

## Model Features & evolution

<details>
<summary><strong>All 98 features used in the model (click to expand)</strong></summary>

### Server Form & Serve Rates (34)
- `srv_ace_rate_short` - Server 28d ace rate
- `srv_ace_rate_last_n` - Server last-8 ace rate
- `srv_ace_rate_med` - Server 180d ace rate
- `srv_ace_rate_long` - Server 540d ace rate
- `srv_ace_rate_surf` - Server surface ace rate
- `srv_ace_recent_momentum` - Short vs medium ace trend
- `srv_ace_last_n_momentum` - Last-8 vs medium ace trend
- `srv_df_rate_short` - Server 28d DF rate
- `srv_df_rate_last_n` - Server last-8 DF rate
- `srv_df_rate_med` - Server 180d DF rate
- `srv_df_rate_long` - Server 540d DF rate
- `srv_df_rate_surf` - Server surface DF rate
- `srv_df_per_2nd_serve_short` - 28d DF per 2nd serve
- `srv_df_per_2nd_serve_last_n` - Last-8 DF per 2nd serve
- `srv_df_per_2nd_serve_med` - 180d DF per 2nd serve
- `srv_df_recent_momentum` - Short vs medium DF trend
- `srv_df_last_n_momentum` - Last-8 vs medium DF trend
- `srv_first_in_rate_short` - Server 28d 1st-serve %
- `srv_first_in_rate_last_n` - Server last-8 1st-serve %
- `srv_first_in_rate_med` - Server 180d 1st-serve %
- `srv_first_in_rate_surf` - Server surface 1st-serve %
- `srv_first_in_recent_momentum` - Short vs medium 1st-serve trend
- `srv_first_won_rate_med` - 180d 1st-serve points won
- `srv_first_won_rate_surf` - Surface 1st-serve points won
- `srv_second_won_rate_med` - 180d 2nd-serve points won
- `srv_second_won_rate_surf` - Surface 2nd-serve points won
- `srv_spw_rate_short` - Server 28d SPW rate
- `srv_spw_rate_last_n` - Server last-8 SPW rate
- `srv_spw_rate_med` - Server 180d SPW rate
- `srv_spw_rate_long` - Server 540d SPW rate
- `srv_spw_rate_surf` - Server surface SPW rate
- `srv_spw_recent_momentum` - Short vs medium SPW trend
- `srv_spw_last_n_momentum` - Last-8 vs medium SPW trend
- `srv_serve_svpt_eff_med` - Server effective sample size

### Returner Tendencies (16)
- `ret_ret_ace_against_short` - Returner 28d aces conceded
- `ret_ret_ace_against_last_n` - Returner last-8 aces conceded
- `ret_ret_ace_against_med` - Returner 180d aces conceded
- `ret_ret_ace_against_long` - Returner 540d aces conceded
- `ret_ret_ace_against_surf` - Returner surface aces conceded
- `ret_ret_df_against_short` - Returner 28d DFs induced
- `ret_ret_df_against_last_n` - Returner last-8 DFs induced
- `ret_ret_df_against_med` - Returner 180d DFs induced
- `ret_ret_df_against_surf` - Returner surface DFs induced
- `ret_ret_spw_against_short` - Returner 28d SPW conceded
- `ret_ret_spw_against_last_n` - Returner last-8 SPW conceded
- `ret_ret_spw_against_med` - Returner 180d SPW conceded
- `ret_ret_spw_against_long` - Returner 540d SPW conceded
- `ret_ret_spw_against_surf` - Returner surface SPW conceded
- `ret_ret_2nd_won_med` - Returner 180d 2nd-serve conceded
- `ret_ret_svpt_eff_med` - Returner effective sample size

### Server × Returner Matchup Interactions (10)
- `srv_ace_matchup_mult` - Multiplicative ace matchup prior
- `srv_ace_matchup_logodds` - Surface log-odds ace matchup
- `srv_ace_short_matchup_logodds` - 28d log-odds ace matchup
- `srv_ace_last_n_matchup_logodds` - Last-8 log-odds ace matchup
- `srv_df_matchup_mult` - Multiplicative DF matchup prior
- `srv_df_matchup_logodds` - Surface log-odds DF matchup
- `srv_df_short_matchup_logodds` - 28d log-odds DF matchup
- `srv_df_last_n_matchup_logodds` - Last-8 log-odds DF matchup
- `srv_spw_matchup_logodds` - Surface log-odds SPW matchup
- `srv_spw_last_n_matchup_logodds` - Last-8 log-odds SPW matchup

### Physical, Ranking, Elo & Fatigue (22)
- `srv_ht` - Server height
- `ret_ht` - Returner height
- `srv_ht_diff` - Height difference
- `srv_age` - Server age
- `ret_age` - Returner age
- `srv_log_rank` - Server log rank
- `ret_log_rank` - Returner log rank
- `srv_log_rank_diff` - Log rank difference
- `srv_elo_blended` - Server blended Elo
- `ret_elo_blended` - Returner blended Elo
- `srv_elo_blended_diff` - Blended Elo difference
- `abs_elo_blended_diff` - Absolute Elo gap
- `srv_elo_surface_diff` - Surface Elo difference
- `srv_elo_win_prob` - Elo win probability
- `srv_elo_matches` - Server Elo matches
- `srv_elo_surface_matches` - Surface Elo matches
- `srv_days_since_last_match` - Server rest days
- `ret_days_since_last_match` - Returner rest days
- `srv_matches_last_14d` - Server 14d matches
- `srv_svpt_last_7d` - Server 7d service load
- `ret_matches_last_14d` - Returner 14d matches
- `ret_svpt_last_7d` - Returner 7d service load

### Court Speed & Tournament Context (16)
- `base_tour_surf_ace_rate` - Tour-surface ace baseline
- `base_tour_surf_df_rate` - Tour-surface DF baseline
- `base_tour_surf_spw_rate` - Tour-surface SPW baseline
- `tourney_hist_ace_rate` - Historical tournament ace rate
- `tourney_hist_df_rate` - Historical tournament DF rate
- `tourney_hist_spw_rate` - Historical tournament SPW rate
- `tourney_hist_ace_residual` - Historical court ace speed
- `tourney_hist_eff_matches` - Historical tournament sample size
- `same_tourney_prior_matches` - Earlier rounds sample size
- `same_tourney_ace_rate` - Current edition ace rate
- `same_tourney_df_rate` - Current edition DF rate
- `same_tourney_spw_rate` - Current edition SPW rate
- `same_tourney_ace_residual` - Current edition ace speed
- `is_hard_indoor` - ATP indoor hard flag
- `round_order` - Tournament round depth
- `draw_size` - Tournament draw size

</details>


<details>
<summary><strong>Model evolution & out-of-sample benchmark</strong></summary>

### Iterative Tuning (Expanding Walk-Forward `2022–2024`, Holdout Frozen)

| Version | Key Changes | Features | Mean NLL ↓ | Key Takeaway |
| :--- | :--- | :---: | :---: | :--- |
| **`v0`** | Baseline structural LightGBM + BO3 MC + global `kappa` | `95` | `2.34896` | Strong jump over Poisson baseline (`2.55+`) |
| **`v1`** | Added calendar-independent `last_n=8` match form window | `109` | `2.34811` | Big drop in ATP Aces Total & WTA DF error |
| **`v2`** | 3-year recency decay, 365d decayed baselines, geometric `last_n` (`0.90`) | `109` | `2.34715` | Fixed era drift across recent seasons (`CRPS 1.64011`) |
| **`v3`** | ATP `Hard → Hard_I / Hard_O` hierarchy + pruned 12 dead features | `98` | `2.34751` | Better calibration (`ECE 0.01770`) & indoor/outdoor split |
| **`v4` (Final)** | Per-surface Empirical Bayes `kappa` & `spw_day_std` (`Hard`/`Clay`/`Grass`) | `98` | **`2.34709`** | Best overall; largest gains on Grass (`-0.0037` NLL) & WTA DF (`-0.0061`) |

### Final Out-of-Sample Benchmark (Frozen Holdout `2025–2026`, `9,399` BO3 Matches)

*Mean metrics across all 8 market slices (`ATP/WTA × Aces/Double Faults × Player/Match Total`):*

| Model | NLL ↓ | CRPS ↓ | MAE ↓ | Main-Line Brier ↓ | Log-Loss ↓ | ECE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`structural_lgbm` (`v4` Final)** | **`2.3833`** | **`1.6906`** | **`2.4226`** | **`0.2472`** | **`0.6876`** | `0.0129` |
| `direct_lgbm_negbin` | `2.3839` | `1.6940` | `2.4253` | `0.2479` | `0.6890` | **`0.0116`** |
| `structural_ridge` | `2.3957` | `1.7110` | `2.4402` | `0.2486` | `0.6910` | `0.0212` |
| `historical_poisson` | `2.6140` | `1.8860` | `2.6223` | `0.2488` | `0.6908` | `0.0453` |

</details>
