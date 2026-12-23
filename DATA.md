# Data

Nothing here is included in the repository. CRSP data are licensed and can't be redistributed.

Files go under `data/`, or wherever `ELASSO_DATA` points.

## For the replication and the studies

1. **The authors' panel.** Stock-month returns and 207 transformed signals, 1960–2021, distributed with the article's supplementary material as `dataFillCsm1960_2021.RDS`. Convert it with `python scripts/prepare_panel.py FILE`, which writes `data/panel/`.
2. **Factor returns**, in `data/factors/`, with these names:

| File | Source |
|---|---|
| `F-F_Research_Data_Factors_CSV.zip`, `F-F_Momentum_Factor_CSV.zip`, `F-F_Research_Data_5_Factors_2x3_CSV.zip` | [Kenneth French's data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) |
| `q5_factors_monthly_2025.csv` | [global-q.org](https://global-q.org/factors.html) |
| `M4.csv` (mispricing factors) | [Robert Stambaugh's page](https://finance.wharton.upenn.edu/~stambaug/) |

3. **Optional: industry codes** for the `cv5_group` arm of `scripts/tuning.py`. Save `industry.npy` in the panel folder: one two-digit SIC code per panel row, from CRSP, as known at the end of the prior month. Without it, run the other rules by name.

## For the rebuilt panel and 2022–2025

1. `pip install -e ".[rebuild]"`, then `python rebuild/pull_wrds.py`. This needs a WRDS account with CRSP access.
2. Download the October 2026 release of [Open Source Asset Pricing](https://www.openassetpricing.com/): the stock-level predictors as `data/osap/Predictors.parquet`, and `data/osap/SignalDoc.csv`.
3. `python rebuild/build_panel.py 202512 data/panel_rebuilt`. It first compares each signal with the authors' panel and stops if a name looks wrong, a signal is missing or its sign is reversed.
4. `ELASSO_PANEL=data/panel_rebuilt python scripts/holdout.py`

Expect differences in the third decimal between machines. In February 1967 only three stocks have a value for `IntanBM`, all of them rounding error around zero, and standardizing turns that into large scores. I left the rule as it was because I had already seen the 2022–2025 results.

A later release will give somewhat different numbers, because Chen and Zimmermann revise signals between releases.
