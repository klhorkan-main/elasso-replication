# E-LASSO in 2022–2025

These are the full results for the months after the paper's sample ends, on the panel that `rebuild/` makes. The [README](README.md) has the main comparison for 1970–2021.

## Result

In 2022–2025, on rebuilt data, E-LASSO leads both versions by 0.24 of Sharpe ratio (90% intervals [−0.01, 0.50] and [0.02, 0.46]). This sits on the boundary of the rule I set in advance, which asks for $t \ge 2$ to say that the LASSO adds. Against the equal blend, the primary comparison, $t = 2.001$, which meets it so narrowly that another machine could land on the other side. Against the estimated blend $t = 1.92$, a tie. The $t$-statistics for 2022–2025 test the difference in mean monthly returns (Newey–West, 12 lags), while the intervals are for the difference in Sharpe ratios, so the two need not agree. I don't read this as a finding either way:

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

E-LASSO under the article's equation (14) avoids the first kind of order dependence. On the rebuilt data it leads by more in 2022–2025 (0.41 against both, $t = 2.66$ and $3.14$), with $R^2_{\mathrm{CSOS}}$ lower by 0.07 and 0.08, and shows no gain over 1970–2021 (−0.02 against both). I hadn't planned this comparison, and I first ran it together with that check, so it is descriptive.
