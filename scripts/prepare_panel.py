"""Turn the authors' stock-month file into the arrays the package reads.

  python scripts/prepare_panel.py path/to/dataFillCsm1960_2021.RDS   (needs `pip install rdata`)
  python scripts/prepare_panel.py path/to/panel.parquet              (the same table, already converted)
"""
import sys
import warnings
from pathlib import Path

import pandas as pd

from elasso import config as C
from elasso.panel import write_panel


def read(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    import rdata
    warnings.filterwarnings("ignore", message="Missing constructor for R class")
    df = rdata.read_rds(path)
    df["date"] = pd.to_datetime(df["date"], unit="D")  # R dates arrive as days since 1970-01-01
    return df


if __name__ == "__main__":
    df = read(Path(sys.argv[1]))
    if list(df.columns[:5]) != C.FRONT:
        raise SystemExit(f"expected the first columns to be {C.FRONT}, got {list(df.columns[:5])}")
    df["date"] = pd.to_datetime(df["date"])
    names = list(df.columns[5:])
    months, frames = zip(*df.groupby("date", sort=True))
    write_panel(list(frames), list(months), names, C.PANEL)
    print(len(months), "months,", len(df), "rows,", len(names), "signals ->", C.PANEL)
