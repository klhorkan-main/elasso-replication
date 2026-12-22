"""Paths and sample settings. Point the environment variables elsewhere to keep data outside the repository."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("ELASSO_DATA", ROOT / "data"))      # raw inputs, never committed
RUNS = Path(os.environ.get("ELASSO_RUNS", ROOT / "runs"))      # cached fits, never committed
PANEL = Path(os.environ.get("ELASSO_PANEL", DATA / "panel"))   # panel arrays (scripts/prepare_panel.py)
FACTORS = DATA / "factors"
RESULTS = ROOT / "results"

FRONT = ["date", "permno", "exchcd", "me", "ret"]              # non-characteristic columns of the authors' file
START, END = "1970-01-01", "2021-12-01"                        # the paper's evaluation window
WINDOWS = {"1": 1, "36": 36, "60": 60, "120": 120, "all": None}
SEED = 20261106
N_JOBS = int(os.environ.get("ELASSO_JOBS", max(1, (os.cpu_count() or 2) - 1)))
