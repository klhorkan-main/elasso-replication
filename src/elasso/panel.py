"""The stock-month panel as arrays, memory-mapped so parallel workers share one copy.

A row holds month t's return and the characteristics known at the end of month t-1.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

NYSE = 1


class Panel:
    def __init__(self, path: Path):
        meta = np.load(path / "panel_meta.npz", allow_pickle=False)
        self.months = [pd.Timestamp(d) for d in meta["months"]]
        self.names = [str(n) for n in meta["names"]]
        self.offset, self.avail = meta["offset"], meta["avail"]
        self.ret, self.me, self.exch, self.permno = meta["ret"], meta["me"], meta["exch"], meta["permno"]
        self.z = np.load(path / "panel_z.npy", mmap_mode="r")

    def rows(self, t: int) -> slice:
        return slice(int(self.offset[t]), int(self.offset[t + 1]))

    def block(self, t: int, cols: np.ndarray, idx: np.ndarray | None = None) -> np.ndarray:
        """Characteristics of month t's stocks, for some columns and (optionally) some stocks."""
        z = self.z[self.rows(t)]
        return np.asarray((z if idx is None else z[idx])[:, cols], dtype=float)

    def stocks(self, t: int, idx: np.ndarray | None = None):
        """Return (percent), market value at the start of the month, exchange code."""
        r = self.rows(t)
        out = self.ret[r], self.me[r], self.exch[r]
        return out if idx is None else tuple(a[idx] for a in out)


@lru_cache(maxsize=2)
def _load(path: str) -> Panel:
    return Panel(Path(path))


def panel() -> Panel:
    return _load(str(C.PANEL))


def write_panel(frames: list[pd.DataFrame], months: list[pd.Timestamp], names: list[str], out: Path) -> None:
    """Write monthly frames (permno, exchcd, me, ret in decimals, characteristics) as arrays."""
    out.mkdir(parents=True, exist_ok=True)
    offset = np.r_[0, np.cumsum([len(f) for f in frames])].astype(np.int64)
    z = np.lib.format.open_memmap(out / "panel_z.npy", mode="w+", dtype="float64", shape=(int(offset[-1]), len(names)))
    avail = np.zeros((len(months), len(names)), dtype=bool)
    for t, f in enumerate(frames):
        x = f[names].to_numpy(float)
        z[offset[t] : offset[t + 1]] = x
        avail[t] = ~np.isnan(x).any(axis=0)  # a signal is usable in a month only if no stock is missing it
    z.flush()
    col = lambda c: np.concatenate([f[c].to_numpy(float) for f in frames])
    np.savez(out / "panel_meta.npz", months=np.array([str(m.date()) for m in months]), names=np.array(names), offset=offset,
             avail=avail, ret=100 * col("ret"), me=col("me"), exch=col("exchcd"), permno=col("permno"))


def universe(p: Panel, t: int, rule: str | None) -> np.ndarray | None:
    """Positions within month t's rows; None means every stock. Uses start-of-month value, so nothing peeks."""
    if rule is None:
        return None
    _, me, ex = p.stocks(t)
    if rule == "nyse":
        return np.flatnonzero(ex == NYSE)
    if rule.startswith("above_nyse_p"):
        return np.flatnonzero(me >= np.quantile(me[ex == NYSE], int(rule[12:]) / 100))
    if rule.startswith("top"):
        return np.sort(np.argsort(-me)[: int(rule[3:])])
    raise ValueError(rule)
