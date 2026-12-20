"""Shared paths and helpers for the experiment scripts."""
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"
RAW = RESULTS / "raw"


def ensure_dirs():
    for d in (FIGURES, TABLES, RAW):
        d.mkdir(parents=True, exist_ok=True)


def parallel(func, jobs, chunksize=2):
    """Run func over jobs on all CPU cores; returns a DataFrame of the results."""
    with Pool() as pool:
        return pd.DataFrame(pool.map(func, jobs, chunksize=chunksize))


def ci95(series):
    """Half-width of the 95% confidence interval of the mean over seeds."""
    return 1.96 * series.std() / np.sqrt(len(series))


def pct(x, _=None):
    return f"{x:.0%}"
