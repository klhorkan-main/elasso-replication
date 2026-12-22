"""Shared by the scripts: cached fits and result files."""
import hashlib
import json
import pickle
from pathlib import Path

import numpy as np

from elasso import config as C, pipeline as P


def cache_folder(*more: str) -> Path:
    """A folder named after the code that makes a fit, the panel and any extra package modules, so a change to either starts afresh."""
    stems = {"estimators", "glmnet_path", "panel", "pipeline", *more}
    z = (C.PANEL / "panel_z.npy").stat()
    parts = [f.read_bytes() for f in sorted((C.ROOT / "src" / "elasso").glob("*.py")) if f.stem in stems]
    parts += [(C.PANEL / "panel_meta.npz").read_bytes(), f"{z.st_size} {z.st_mtime_ns}".encode()]
    path = C.RUNS / hashlib.sha256(b"".join(parts)).hexdigest()[:12]
    path.mkdir(parents=True, exist_ok=True)
    return path


def cached(name: str, make):
    """Fits take seconds to minutes, so scripts share them."""
    path = cache_folder() / f"{name}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())
    out = make()
    path.write_bytes(pickle.dumps(out))
    return out


def lasso_fit(uni=None):
    return cached(f"lasso_{uni}", lambda: P.fit("lasso", uni))


def plain_fit(method="wls", uni=None):
    return cached(f"{method}_{uni}", lambda: P.fit(method, uni, select=False))


def save(name: str, obj) -> None:
    def plain(x):
        if isinstance(x, np.generic):
            return x.item()
        raise TypeError(type(x))
    C.RESULTS.mkdir(exist_ok=True)
    (C.RESULTS / name).write_text(json.dumps(obj, indent=1, default=plain) + "\n")
    print("wrote", name, flush=True)
