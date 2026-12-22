import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path[:0] = [str(Path(__file__).parents[1] / d) for d in ("src", "scripts", "rebuild")]

from elasso import config as C  # noqa: E402
from elasso.panel import write_panel  # noqa: E402

T, J = 40, 8


def make_frames(seed=0, n=150):
    """A small market: 8 signals, 3 of them priced. Signal 7 starts late, and stocks come and go."""
    rng = np.random.default_rng(seed)
    names = [f"x{j}" for j in range(J)]
    beta = np.r_[1.0, -0.6, 0.4, np.zeros(J - 3)]
    frames, months = [], list(pd.date_range("1970-01-01", periods=T, freq="MS"))
    for t in range(T):
        ids = np.sort(rng.choice(np.arange(1000, 1200), n + t % 7, replace=False))
        z = rng.standard_normal((len(ids), J))
        ret = (z @ beta + 4 * rng.standard_normal(len(ids))) / 100
        if t < 10:
            z[:, 7] = np.nan
        frames.append(pd.DataFrame({"permno": ids, "exchcd": rng.integers(1, 4, len(ids)), "me": rng.lognormal(3, 1.5, len(ids)), "ret": ret, **dict(zip(names, z.T))}))
    return frames, months, names


@pytest.fixture
def market(tmp_path, monkeypatch):
    """Returns a function that writes frames as the active panel, so a test can alter the data and refit."""
    count = iter(range(100))

    def use(frames, months, names):
        folder = tmp_path / str(next(count))
        write_panel(frames, months, names, folder)
        monkeypatch.setattr(C, "PANEL", folder)
    return use
