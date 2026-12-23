"""Draw the paper's figures from the files in results/. Needs no data."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from elasso import config as C

BLUE, RED, ORANGE, GRAY, INK, BAND = "#2a78d6", "#a3312f", "#c07a1a", "#6b6b6b", "#1a1a1a", "#eef1f5"  # E-LASSO, no LASSO, selector
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#9a9a9a", "axes.linewidth": 0.7, "axes.titlesize": 10, "axes.titlelocation": "left", "legend.frameon": False, "pdf.fonttype": 42})
R2 = r"$R^2_{\mathrm{CSOS}}$ (%)"
SERIES = {"e_lasso": ("E-LASSO", BLUE), "no_lasso_est": ("No LASSO", RED)}


def load(name):
    return json.loads((C.RESULTS / name).read_text())


def save(fig, name):
    (C.ROOT / "figures").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(C.ROOT / "figures" / f"{name}.{ext}", dpi=200, bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else None)
    plt.close(fig)
    print("wrote", name)


def equivalence():
    c, h = load("comparison.json"), load("holdout.json")
    v = c["variants"]
    rows = [(r"Main sample, $\theta=0.5$", c["primary"]["vs_no_lasso_half"]), (r"Main sample, $\theta$ estimated", c["primary"]["vs_no_lasso_est"]),
            (r"Equation (14), $\theta=0.5$", c["eq14"]["vs_no_lasso_half"]), (r"Equation (14), $\theta$ estimated", c["eq14"]["vs_no_lasso_est"]),
            (r"$\theta$ averaged over 36 months", v["theta_36_months"]), (r"$\theta$ averaged over 60 months", v["theta_60_months"]), (r"$\theta$ averaged over 120 months", v["theta_120_months"]),
            (r"Decile sort, $\theta=0.5$", v["deciles_theta_half"]), (r"Decile sort, $\theta$ estimated", v["deciles_theta_est"]),
            (r"Rebuilt data, $\theta=0.5$", h["1970-2021"]["vs_no_lasso_half"]), (r"Rebuilt data, $\theta$ estimated", h["1970-2021"]["vs_no_lasso_est"]),
            (r"2022–2025, $\theta=0.5$", h["2022-2025"]["vs_no_lasso_half"]), (r"2022–2025, $\theta$ estimated", h["2022-2025"]["vs_no_lasso_est"])]
    fig, ax = plt.subplots(figsize=(6.3, 4.1))
    ax.axvspan(-0.10, 0.10, color=BAND, zorder=0)
    ax.vlines(0, -0.6, len(rows) - 0.5, color="#9a9a9a", lw=0.7)
    for y, (_, r) in enumerate(reversed(rows)):
        d = r["d_sharpe"]
        ax.plot(d["ci90"], [y, y], color=BLUE, lw=1.6)
        ax.plot(d["est"], y, "o", color=BLUE, ms=6, mfc=BLUE if d["equivalent"] else "white", mew=1.4)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.set_xlabel("Sharpe ratio, E-LASSO minus no LASSO (90% interval)")
    ax.set_ylim(-0.6, len(rows) + 0.1)
    ax.text(0, len(rows) - 0.3, "equivalence band, ±0.10", ha="center", color=GRAY, fontsize=9)
    save(fig, "equivalence")


def cumulative():
    m = pd.read_csv(C.RESULTS / "monthly_series.csv", header=[0, 1], index_col=0, parse_dates=True)
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.7), gridspec_kw={"wspace": 0.3})
    x = pd.DataFrame({k: np.log1p(m[k]["ls"] / 100).cumsum() for k in SERIES})
    for k, (lab, col) in SERIES.items():
        ax[0].plot(x.index, x[k], color=col, lw=1.4, label=lab)
        ax[1].plot(m.index, m[k]["ls"].rolling(60).mean() / m[k]["ls"].rolling(60).std() * np.sqrt(12), color=col, lw=1.4, label=lab)
    ax[0].set_title("A. Log cumulative long-short return")
    ax[1].set_title("B. Trailing 60-month Sharpe ratio")
    ax[1].set_ylim(0)
    ax[0].legend(loc="upper left", fontsize=9)
    save(fig, "cumulative")


def averaging():
    d = pd.read_csv(C.RESULTS / "averaging.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.6), gridspec_kw={"wspace": 0.3})
    for s, lab, col, mk in (("lasso", "LASSO slopes", BLUE, "o"), ("wls", "least-squares slopes", RED, "s")):
        g = d[d["s_step"] == s]
        for a, col_name in zip(ax, ("sharpe", "r2csos")):
            a.plot(range(5), g[col_name], color=col, marker=mk, ms=5, lw=1.4, label=lab, mfc=col if mk == "o" else "white")
    for a, t in zip(ax, ("A. Sharpe ratio", "B. " + R2)):
        a.set_xticks(range(5), ["1", "36", "60", "120", "all"])
        a.set_xlabel("Months of slopes averaged")
        a.set_title(t)
    ax[1].axhline(0, color="#9a9a9a", lw=0.7)
    ax[0].set_ylim(0)
    ax[0].legend(loc="lower right", fontsize=9)
    save(fig, "averaging")


def tuning():
    d = load("tuning.json")
    base = load("comparison.json")["models"]["no_lasso_est"]["sharpe"]
    names = {"aicc": "AICc (paper)", "cv5": "5-fold CV", "cv5_ew": "CV, equal weights", "cv5_group": "CV by industry", "aicc_neff": "AICc, effective $n$"}
    offset = {"cv5": (8, -5), "cv5_ew": (8, 7), "cv5_group": (8, -9), "aicc": (-6, -13)}
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    ax.axhline(base, color=RED, lw=1.2, ls="--")
    ax.text(100, base + 0.03, f"no LASSO, {base:.2f}", color=INK, ha="center", fontsize=9)
    for k, lab in ((k, v) for k, v in names.items() if k in d):
        ax.plot(d[k]["s_kept_median"], d[k]["sharpe"], "o", color=BLUE, ms=7)
        dx, dy = offset.get(k, (7, -3))
        ax.annotate(f"{lab}, {d[k]['sharpe']:.2f}", (d[k]["s_kept_median"], d[k]["sharpe"]), xytext=(dx, dy), textcoords="offset points", ha="right" if dx < 0 else "left", fontsize=9, color=INK)
    ax.set(xlim=(0, 200), ylim=(0, 1.9), xlabel="Signals S-LASSO keeps in the median month (197 available)", ylabel="Sharpe ratio")
    save(fig, "tuning")


def positive_control():
    d = load("positive_control.json")
    groups = [("5 of 207 signals\nplanted", d["5 signals planted"], "_mean"), ("20 of 207 signals\nplanted", d["20 signals planted"], "_mean"), ("Real returns", d["real data"], "")]
    fig, ax = plt.subplots(figsize=(6.3, 2.8))
    for i, (_, g, end) in enumerate(groups):
        for off, key, col in ((-0.19, "selector", ORANGE), (0.19, "e_lasso", BLUE)):
            v = g[f"{key}_gap{end}"]
            ax.bar(i + off, v, width=0.34, color=col, label={"selector": "Select after averaging", "e_lasso": "E-LASSO"}[key] if i == 0 else None)
            ax.annotate(f"{v:+.2f}".replace("-", "−"), (i + off, v), xytext=(0, 3 if v > 0 else -11), textcoords="offset points", ha="center", fontsize=9)
    ax.axhline(0, color="#9a9a9a", lw=0.7)
    ax.set_xticks(range(3), [g[0] for g in groups])
    ax.set(ylabel=R2 + "\nminus the best no-LASSO blend", ylim=(-0.75, 0.36))
    ax.legend(loc="lower left", fontsize=9)
    save(fig, "positive_control")


if __name__ == "__main__":
    for draw in (equivalence, cumulative, averaging, tuning, positive_control):
        try:
            draw()
        except FileNotFoundError as e:
            print("skipped", draw.__name__, "-", e.filename)
