# E-LASSO without the LASSO

[![tests](https://github.com/klhorkan-main/elasso-replication/actions/workflows/tests.yml/badge.svg)](https://github.com/klhorkan-main/elasso-replication/actions/workflows/tests.yml)

E-LASSO is a machine-learning method for predicting which stocks will beat the others next month, from Han, He, Rapach and Zhou (2024). I reproduced the paper's main results, then replaced both of its LASSO steps with least squares and a plain average. From 1970 to 2021 the simpler versions did about as well, with Sharpe ratios of 1.65 and 1.67 against 1.65 for the original, before trading costs. In 2022–2025 E-LASSO came out ahead, but by too fragile a margin to settle the question.

![Sharpe ratio of E-LASSO minus the version without the LASSO, with 90% intervals, for thirteen comparisons. The two main ones sit near zero and inside the ±0.10 band. The two for 2022–2025 are near 0.24, with intervals that run from about zero to 0.5.](figures/equivalence.png)

Dots to the right of zero favor E-LASSO. A filled dot means the whole interval is inside ±0.10, the margin I set for calling two Sharpe ratios equivalent. The method blends two forecasts, and $\theta$ is the blend weight, either fixed at 0.5 or estimated. "Main sample" is 1970–2021 on the authors' data.

## The replication

The paper is "Cross-sectional expected returns: new Fama–MacBeth regressions in the era of machine learning," *Review of Finance* 28(6), 1807–1831 ([doi:10.1093/rof/rfae027](https://doi.org/10.1093/rof/rfae027)).

The code reproduces the 314 numbers I checked (Table 1, the encompassing test, Table 3, footnote 26, and appendix Tables AIII and AIV) to the printed digit, by following the authors' published R code. That code pairs each combination weight with the next signal in the list rather than its own. With the pairing the paper describes (eq. 14), 231 of the 314 match, and the Sharpe ratio is 1.63 instead of 1.65.

## The test

E-LASSO blends two forecasts, each built with a LASSO. I replaced the first LASSO with weighted least squares and the second with a plain average, and kept everything else. The equal-blend version also fixes the blend weight, so the estimated blend changes one thing less. I had named the equal blend as the primary comparison in advance.

Each month the portfolio buys the fifth of stocks with the highest forecasts and shorts the fifth with the lowest, using NYSE breakpoints and value weights. $R^2_{\mathrm{CSOS}}$ is the paper's out-of-sample measure of how well the forecasts explain differences in return between stocks.

| 1970–2021, 624 months | Sharpe ratio | $R^2_{\mathrm{CSOS}}$ (%) | Sharpe gap, E-LASSO minus this row [90% interval] |
|---|---|---|---|
| E-LASSO, as published | 1.648 | 0.448 | |
| No LASSO, equal blend ($\theta=0.5$) | 1.645 | 0.464 | 0.003 [−0.069, 0.074] |
| No LASSO, estimated blend | 1.668 | 0.463 | −0.019 [−0.085, 0.046] |

Both intervals sit inside ±0.10, the margin I set for calling two Sharpe ratios equivalent. On $R^2_{\mathrm{CSOS}}$ the versions without the LASSO are ahead by 0.016 and 0.015 percentage points ($t$ about 2). With the pairing in eq. 14, the Sharpe gaps are −0.014 [−0.116, 0.088] against the equal blend and −0.036 [−0.140, 0.069] against the estimated one. Those intervals reach past −0.10, so I can't call that version equivalent.

The first LASSO's AICc penalty keeps 171 of 197 signals in the median month, so it is close to least squares. On its own it does improve accuracy: $R^2_{\mathrm{CSOS}}$ is 0.080 with the LASSO and −0.030 without ($t = 7.3$), at the same Sharpe ratio. Blending removes that advantage. The second LASSO keeps 62, but the combination forecast varies little across stocks, so it moves the blend little.

All of this is before costs. Every version turns over about 140% a month across the two legs. With assumed one-way costs of 0.05% for the largest stocks up to 1% for the smallest, the Sharpe ratios are 1.23 for E-LASSO and 1.23 and 1.25 without the LASSO.

## 2022–2025

On rebuilt data, E-LASSO leads both versions by 0.24 of Sharpe ratio (90% intervals [−0.01, 0.50] and [0.02, 0.46]). The rule I set in advance asks for $t \ge 2$ on the difference in mean monthly returns to say that the LASSO adds. Against the equal blend, the primary comparison, $t = 2.001$, so read literally the rule says that the LASSO adds. Against the estimated blend, $t = 1.92$. I don't rely on that verdict:

- my rule didn't name a lag length. I used 12 Newey–West lags, as everywhere else, and with six or fewer $t$ is between 1.3 and 1.8;
- 48 months are few for 12 lags. In simulations with no true difference, $|t| \ge 2$ comes up 13% of the time instead of 5%, so the intervals above are too narrow as well;
- without 2025 the gaps are 0.22 and 0.16 ($t = 1.38$ and $1.03$), and dropping a single month takes the primary $t$ below 2 in 28 of 48 cases;
- both miss the stricter cutoff of 2.39 that I had also set, and $R^2_{\mathrm{CSOS}}$ does not improve;
- I have run these months four times, and the verdict has changed with corrections I made to the data after seeing results.

The latest correction (December 2026) fixed two swapped signal names in the rebuilt data. Before it, the gap was 0.23 and $t = 1.93$, just short of the rule. Nothing on the authors' own data is affected. E-LASSO under eq. 14 leads by more in these months, 0.41, in a comparison I hadn't planned. [HOLDOUT.md](HOLDOUT.md) has every run, the correction and the remaining checks.

## Limits

- The result covers this signal set, this penalty rule and a universe of thousands of stocks.
- On the rebuilt data for 1970–2021 the Sharpe gaps are −0.03 and −0.02, but the intervals reach slightly past −0.10, so the equivalence test doesn't pass there. The small $R^2_{\mathrm{CSOS}}$ deficit doesn't carry over to that data either.
- Equivalence is a full-sample result. Only 7 of 18 comparisons within subsamples pass the ±0.10 test. In 2000–2021 the 90% intervals are [−0.15, 0.09] and [−0.14, 0.08], too wide to say either way.
- All versions earned much less after 2000: E-LASSO's Sharpe ratio is 2.32 for 1970–1999 and 0.99 for 2000–2021.
- In 1961–1969, before the paper's evaluation starts, E-LASSO was more accurate than the equal blend ($R^2_{\mathrm{CSOS}}$ 0.72 against 0.50, $t = 2.19$), though its Sharpe ratio was lower (1.90 against 2.22, $t = -2.07$).
- Without the LASSO, the forecasts blow up in some months once the universe is cut to the largest 1,000 stocks or fewer: average $R^2_{\mathrm{CSOS}}$ is hugely negative, while E-LASSO's stays positive. Sharpe ratios stay close down to the largest 500. Ridge regression, which selects nothing, matches E-LASSO's Sharpe ratio there, but in the largest 200 stocks its average $R^2_{\mathrm{CSOS}}$ turns negative (its median stays positive).
- Stocks that delist during a month are left out of that month, as in the authors' file, so delisting returns are missing from every portfolio.
- I chose this question after running many others on the same data and after seeing the first three runs of 2022–2025, though the rule for those months was written before I opened them. The ±0.10 margin is my choice. I set it after seeing the main Sharpe ratios and those runs, and before running the variants, so read the main comparison as descriptive.

## Layout

| Path | Contents |
|---|---|
| `src/elasso/` | The method: LASSO solver, both forecast steps, blending, evaluation, inference |
| `scripts/` | One script per study, writing to `results/`, plus `figures.py` |
| `rebuild/` | Rebuilds the stock-month panel from CRSP and Chen–Zimmermann signals, through 2025 |
| `HOLDOUT.md` | The 2022–2025 results in full, with the correction and every earlier run |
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

The Table 4 alphas aren't among the 314. Mine are in `results/table4.csv`. I used current factor files, which may differ from the authors', so I don't count them as reproduced.

## How this was made

An AI agent (Claude, by Anthropic) wrote and ran the code under my direction. I set the rules for each test and decided what to claim.

## License

GPL-2.0. The solver in `src/elasso/glmnet_path.py` is a port of the algorithm in the R package [glmnet](https://cran.r-project.org/package=glmnet), which is GPL-2. The authors' R code isn't included.
