# E-LASSO in 2022–2025

These are the full results for the months after the paper's sample ends, on the panel that `rebuild/` makes. The [README](README.md) has the main comparison for 1970–2021.

## Result

In 2022–2025, on rebuilt data, E-LASSO leads both versions by 0.24 of Sharpe ratio (90% intervals [−0.01, 0.50] and [0.02, 0.46]). This sits on the boundary of the rule I set in advance, which asks for $t \ge 2$ to say that the LASSO adds. Against the equal blend, the primary comparison, $t = 2.001$, so read literally the rule says that the LASSO adds, but so narrowly that another machine could land on the other side. Against the estimated blend $t = 1.92$, a tie under the rule. The $t$-statistics for 2022–2025 test the difference in mean monthly returns (Newey–West, 12 lags), while the intervals are for the difference in Sharpe ratios, so the two need not agree. I don't rely on the rule's verdict, for the reasons below.

## The rule

I set it before reading any month from 2022 on. In the original wording:

- **The LASSO adds:** E-LASSO is ahead by at least 0.15 of Sharpe ratio or 0.05 of $R^2_{\mathrm{CSOS}}$, with a $t$-statistic of at least 2 on the paired monthly difference.
- **Tie holds:** the Sharpe gap is at most 0.25 and the $R^2_{\mathrm{CSOS}}$ gap at most 0.10 in absolute value, and the $t$-statistic for returns is below 2 in absolute value. "Tie" on this page always means this, which is looser than the ±0.10 margin for equivalence in the README.
- **Inconclusive:** anything else.

A stricter bar of 2.39 was to be reported alongside, because I planned three main tests on these months. There is no public timestamp for the rule: this repository's first commit already contains the results.

**The rule didn't name a lag length**, and the choice decides the verdict:

| Newey–West lags | 0 | 3 | 6 | 12 (used) | 18 |
|---|---|---|---|---|---|
| $t$, equal blend | 1.28 | 1.44 | 1.77 | 2.00 | 2.79 |
| $t$, estimated blend | 1.29 | 1.50 | 1.72 | 1.92 | 2.25 |
| $t$, eq. 14 against equal blend | 1.90 | 1.76 | 1.81 | 2.66 | 3.42 |
| $t$, eq. 14 against estimated blend | 2.05 | 1.95 | 2.06 | 3.14 | 4.11 |

Twelve is what I use everywhere else, but it is long for 48 months. In simulated independent returns with no true difference, $|t| \ge 2$ comes up 13% of the time with 12 lags, not 5%, and the 5% cutoff would be about 2.8. The 90% intervals above are too narrow for the same reason. At 624 months this hardly matters.

## Why I don't rely on it

- both miss the stricter cutoff of 2.39 that I had also set, and both are below 2 with six lags or fewer;
- without 2025 the result is a tie (gaps 0.22 and 0.16, $t = 1.38$ and $1.03$);
- dropping one month takes $t$ below 2 in 28 of 48 cases against the equal blend and in 35 against the estimated blend;
- $R^2_{\mathrm{CSOS}}$ does not improve;
- the verdict has changed with corrections I made to the data after seeing results for these months.

## Correction, December 2026

Earlier versions of this repository gave the Sharpe gap as 0.23 ($t = 1.93$ and $1.85$), a narrow tie. `rebuild/build_panel.py` had two signal names swapped: the authors' `zerotrade` is the release's `zerotrade6M`, and their `zerotradeAlt1` is its `zerotrade1M`. The reason for the change is that match (the rank correlation of `zerotradeAlt1` with `zerotrade1M` is 1.000, and of `zerotrade` with `zerotrade6M` 0.971), not the result, whose direction I knew when I made it. The order of the signals matters in two ways: the authors' code gives each signal the selection result of the next one in the list, and the LASSO solver stops at a tolerance, so its slopes depend slightly on the order. Nothing on the authors' own panel is affected. The build now checks the names against the authors' panel and stops if they look wrong.

## The four runs

I have run 2022–2025 four times. The first build, which left infinite signal values in, met the rule against the equal blend (gap 0.26, $t = 2.53$) but not the estimated blend (0.21, $t = 1.97$). The second treated them as missing and gave the narrow tie of 0.23. The third, a partial run to find out why, gave 0.06 and 0.05, also a tie, and was never a candidate result. The fourth corrects the names. A check made before the fourth run, which corrected the names but kept slopes fitted in the old order, gave 0.27 ($t = 2.21$ and $2.06$). The `holdout_*.json` files in `results/` hold the first three runs, all of which used the swapped names, and that check.

## Under the article's equation (14)

E-LASSO under the article's equation (14) avoids the first kind of order dependence. On the rebuilt data it leads by more in 2022–2025 (0.41 against both, $t = 2.66$ and $3.14$ with 12 lags, about 2 with six or fewer), with $R^2_{\mathrm{CSOS}}$ lower by 0.07 and 0.08, and shows no gain over 1970–2021 (−0.02 against both). I hadn't planned this comparison, and I first ran it together with that check, so it is descriptive.

## Weak points of the rebuilt data

- **Signal matches.** Most rebuilt signals track the authors' closely, but 29 of 206 have a rank correlation below 0.9 with the authors' version, and 10 of those are below 0.5 (`results/signal_match.csv`).
- **A change of source.** The older CRSP monthly file ends in December 2024, so 2025 comes from its replacement. That is also the year the 2022–2025 result depends on. I haven't tested whether the switch matters.
