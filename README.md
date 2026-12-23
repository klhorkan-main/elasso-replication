# E-LASSO without the LASSO

[![tests](https://github.com/klhorkan-main/elasso-replication/actions/workflows/tests.yml/badge.svg)](https://github.com/klhorkan-main/elasso-replication/actions/workflows/tests.yml)

A replication of Han, He, Rapach and Zhou (2024), "Cross-sectional expected returns: new Fama–MacBeth regressions in the era of machine learning," *Review of Finance* 28(6), 1807–1831 ([doi:10.1093/rof/rfae027](https://doi.org/10.1093/rof/rfae027)), and a test of what its LASSO steps add.

**The replication.** The code reproduces the 314 numbers I checked (Table 1, the encompassing test, Table 3, footnote 26, and appendix Tables AIII and AIV) to the printed digit, by following the authors' published R code. That code pairs each combination weight with the next signal in the list rather than its own. With the pairing the paper describes (eq. 14), 231 of the 314 match, and the Sharpe ratio is 1.63 instead of 1.65.

**The test.** E-LASSO blends two forecasts, each built with a LASSO. I replaced the first LASSO with weighted least squares and the second with a plain average, and kept everything else. The equal-blend version also fixes the blend weight, so the estimated blend is the clean comparison.

| 1970–2021, 624 months | Sharpe ratio | $R^2_{\mathrm{CSOS}}$ (%) | Sharpe gap, E-LASSO minus this row [90% interval] |
|---|---|---|---|
| E-LASSO, as published | 1.648 | 0.448 | |
| No LASSO, equal blend ($\theta=0.5$) | 1.645 | 0.464 | 0.003 [−0.069, 0.074] |
| No LASSO, estimated blend | 1.668 | 0.463 | −0.019 [−0.085, 0.046] |

Both intervals sit inside ±0.10, the margin I set for calling two Sharpe ratios equivalent. On $R^2_{\mathrm{CSOS}}$ the versions without the LASSO are slightly ahead, by 0.016 and 0.015 percentage points. With the pairing in eq. 14, the Sharpe gaps are −0.014 [−0.116, 0.088] against the equal blend and −0.036 [−0.140, 0.069] against the estimated one. Those intervals reach past −0.10, so I can't call that version equivalent.

The first LASSO's AICc penalty keeps 171 of 197 signals in the median month, so it is close to least squares. The second LASSO keeps 62, but the combination forecast varies little across stocks, so it moves the blend little.

**What this doesn't show.**
- The result covers this signal set, this penalty rule and a universe of thousands of stocks.
- In 2022–2025, on rebuilt data, E-LASSO leads both versions by 0.24 of Sharpe ratio (90% intervals [−0.01, 0.50] and [0.02, 0.46]). This sits on the boundary of the rule I set in advance, which asks for $t \ge 2$ to say that the LASSO adds. Against the equal blend, the primary comparison, $t = 2.001$, which meets it so narrowly that another machine could land on the other side. Against the estimated blend $t = 1.92$, a tie. The $t$-statistics for 2022–2025 test the difference in mean monthly returns (Newey–West, 12 lags), while the intervals are for the difference in Sharpe ratios, so the two need not agree. I don't read this as a finding either way:
  - both miss the stricter cutoff of 2.39 that I had also set, and both are below 2 with six lags or fewer;
  - without 2025 the result is a tie (gaps 0.22 and 0.16, $t = 1.38$ and $1.03$);
  - dropping one month takes $t$ below 2 in 28 of 48 cases against the equal blend and in 35 against the estimated blend;
  - $R^2_{\mathrm{CSOS}}$ does not improve;
  - the verdict has changed with corrections I made to the data after seeing results for these months.
- **Correction (December 2026).** Earlier versions of this repository gave that gap as 0.23 ($t = 1.93$ and $1.85$), a narrow tie. `rebuild/build_panel.py` had two signal names swapped: the authors' `zerotrade` is the release's `zerotrade6M`, and their `zerotradeAlt1` is its `zerotrade1M`. The reason for the change is that match (the rank correlation of `zerotradeAlt1` with `zerotrade1M` is 1.000, and of `zerotrade` with `zerotrade6M` 0.971), not the result, whose direction I knew when I made it. The order of the signals matters in two ways: the authors' code gives each signal the selection result of the next one in the list, and the LASSO solver stops at a tolerance, so its slopes depend slightly on the order. Nothing on the authors' own panel is affected. The build now checks the names against the authors' panel and stops if they look wrong.
- I have run 2022–2025 four times. The first build, which left infinite signal values in, met the rule against the equal blend (gap 0.26, $t = 2.53$) but not the estimated blend (0.21, $t = 1.97$). The second treated them as missing and gave the tie above. The third, a partial run to find out why, gave 0.06 and 0.05, also a tie, and was never a candidate result. The fourth corrects the names. A check made before the fourth run, which corrected the names but kept slopes fitted in the old order, gave 0.27 ($t = 2.21$ and $2.06$). The `holdout_*.json` files below hold the first three runs, all of which used the swapped names, and that check.
- E-LASSO under the article's equation (14) avoids the first kind of order dependence. On the rebuilt data it leads by more in 2022–2025 (0.41 against both, $t = 2.66$ and $3.14$), with $R^2_{\mathrm{CSOS}}$ lower by 0.07 and 0.08, and shows no gain over 1970–2021 (−0.02 against both). I hadn't planned this comparison, and I first ran it together with that check, so it is descriptive.
- On the rebuilt data for 1970–2021 the Sharpe gaps are −0.03 and −0.02, but the intervals reach slightly past −0.10, so the equivalence test doesn't pass there. The small $R^2_{\mathrm{CSOS}}$ deficit doesn't carry over to that data either.
- In 1961–1969, before the paper's evaluation starts, E-LASSO was more accurate than the equal blend ($R^2_{\mathrm{CSOS}}$ 0.72 against 0.50, $t = 2.19$), though its Sharpe ratio was lower (1.90 against 2.22).
- In small universes plain least squares breaks down and E-LASSO holds up better. Ridge regression, which selects nothing, matches E-LASSO's Sharpe ratio there, but in the largest 200 stocks its average $R^2_{\mathrm{CSOS}}$ turns negative (its median stays positive).
- Stocks that delist during a month are left out of that month, as in the authors' file, so delisting returns are missing from every portfolio.
- I chose this question after running many others on the same data and after seeing the first three runs of 2022–2025, though the rule for those months was written before I opened them. The ±0.10 margin is my choice. I set it after seeing the main Sharpe ratios and those runs, and before running the variants, so read the main comparison as descriptive.

## Layout

| Path | Contents |
|---|---|
| `src/elasso/` | The method: LASSO solver, both forecast steps, blending, evaluation, inference |
| `scripts/` | One script per study, writing to `results/`, plus `figures.py` |
| `rebuild/` | Rebuilds the stock-month panel from CRSP and Chen–Zimmermann signals, through 2025 |
| `reference/printed_values.csv` | The 314 numbers printed in the paper, used as the answer key |
| `results/`, `figures/` | Output: summary statistics and monthly portfolio returns, no stock-level data |
| `tests/` | Run on synthetic data and the committed results, so they need no download |

## Run it

```bash
pip install -e ".[test]"
make test       # synthetic data and the committed results, about ten seconds
make figures    # redraws the figures from results/
```

The studies need the data described in [DATA.md](DATA.md). Then:

```bash
pip install rdata
python scripts/prepare_panel.py path/to/dataFillCsm1960_2021.RDS
make reproduce  # the paper's tables, as coded and under eq. 14
make studies    # everything else on the authors' data
```

The panel takes about 6 GB of disk. I ran everything on a 15-core laptop with 24 GB of memory: `make reproduce` takes about a minute and `make studies` about half an hour. Set `ELASSO_JOBS` lower if memory runs short, and run one script at a time.

| Result file | Script |
|---|---|
| `reproduction.csv`, `shift.json`, `table4.csv` | `reproduce.py` |
| `comparison.json`, `factorial.json`, `monthly_series.csv` | `ablation.py main` |
| `averaging.csv`, `mechanism.json`, `slices.json`, `steps.json`, `universes.csv`, `trading.json` | `ablation.py` with the matching part name |
| `tuning.json` | `tuning.py` |
| `positive_control.csv`, `positive_control.json` | `positive_control.py` |
| `random_universes.csv` | `random_universes.py` |
| `holdout.json`, `monthly_series_rebuilt.csv` | `holdout.py`, on the panel from `rebuild/` |
| `signal_match.csv` | `rebuild/build_panel.py`. How closely each rebuilt signal matches the authors' |
| `holdout_superseded_build.json` | None. Summary numbers from the first 2022–2025 build, before the fix for infinite values. For the record only |
| `holdout_swapped_names.json` | None. The results published before the two signal names were corrected (commit 8d5dd19), and the check made before the full rerun. For the record only |
| `holdout_diagnostic_run.json` | None. Summary numbers from the partial 2022–2025 run, and counts of the infinite values. A diagnosis, not a result |

## Settings inferred by matching

The paper and its code leave a few settings open. I chose the ones that reproduce the printed values:
- the t-statistics on average payoffs use a prewhitened Newey–West estimator with 120 lags;
- each signal's first usable month is dropped from its average payoff.

These two choices affect 210 of the 314 numbers: the 207 average payoffs and the three counts in footnote 26. Without dropping the first month, 193 of the 207 averages still match.

The Table 4 alphas aren't among the 314. Mine are within 0.2 percentage points of the printed ones (`results/table4.csv`), and I used current factor files, which may differ from the authors'.

## How this was made

An AI agent (Claude, by Anthropic) wrote and ran the code under my direction. I set the rules for each test and decided what to claim.

## License

GPL-2.0. The solver in `src/elasso/glmnet_path.py` is a port of the algorithm in the R package [glmnet](https://cran.r-project.org/package=glmnet), which is GPL-2. The authors' R code isn't included.
