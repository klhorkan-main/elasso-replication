# E-LASSO without the LASSO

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
- In 2022–2025, on rebuilt data, the Sharpe ratio favors E-LASSO, by 0.23 against both versions, while $R^2_{\mathrm{CSOS}}$ shows no gain. The 90% interval is [−0.02, 0.48] against the equal blend and [0.01, 0.45] against the estimated blend. The result narrowly misses the rule I set in advance ($t = 1.93$ and $1.85$, where it asks for 2), and 48 months are too few to settle it. An earlier build of the same data, before I fixed how infinite signal values were handled, gave a gap that met my rule for "the LASSO adds".
- On the rebuilt data for 1970–2021 the Sharpe gaps are −0.03 and −0.02, but the intervals reach slightly past −0.10, so the equivalence test doesn't pass there. The small $R^2_{\mathrm{CSOS}}$ deficit doesn't carry over to that data either.
- In 1961–1969, before the paper's evaluation starts, E-LASSO was more accurate than the equal blend ($R^2_{\mathrm{CSOS}}$ 0.72 against 0.50, $t = 2.19$), though its Sharpe ratio was lower (1.90 against 2.22).
- In small universes plain least squares breaks down and E-LASSO holds up better. Ridge regression, which selects nothing, matches E-LASSO's Sharpe ratio there, but in the largest 200 stocks its average $R^2_{\mathrm{CSOS}}$ turns negative (its median stays positive).
- Stocks that delist during a month are left out of that month, as in the authors' file, so delisting returns are missing from every portfolio.
- I chose this question after running many others on the same data, and the ±0.10 margin is my choice. I set it after seeing the main Sharpe ratios and before running the variants, so read the main comparison as descriptive.

## Layout

| Path | Contents |
|---|---|
| `src/elasso/` | The method: LASSO solver, both forecast steps, blending, evaluation, inference |
| `scripts/` | One script per study. Each writes to `results/` |
| `rebuild/` | Rebuilds the stock-month panel from CRSP and Chen–Zimmermann signals, through 2025 |
| `reference/printed_values.csv` | The 314 numbers printed in the paper, used as the answer key |
| `results/`, `figures/` | Output: summary statistics and monthly portfolio returns, no stock-level data |
| `tests/` | Run on synthetic data, so they need no download |

## Run it

```bash
pip install -e ".[test]"
make test       # synthetic data, about ten seconds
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
