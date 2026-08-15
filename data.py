"""Real US Treasury par-yield data ingestion.

Pulls daily Treasury par yield curve rates straight from the U.S. Treasury's
public data feed — no API key required:

    https://home.treasury.gov/.../daily-treasury-rates.csv/<YEAR>/all

Builds a (date x tenor) panel, caches it locally as Parquet/CSV, and falls back
to the cache when offline. This is the data layer that lets the rest of the
toolkit calibrate on real history instead of hand-tuned numbers.
"""

from __future__ import annotations

import datetime as _dt
import ssl
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).parent / "data_cache"
CACHE.mkdir(exist_ok=True)

# First year of history to calibrate on.
START_YEAR = 2019


def default_years() -> range:
    """Calibration window: START_YEAR through the current year, inclusive.

    Computed at call time rather than hardcoded so the toolkit keeps picking up
    the current year's data instead of silently going stale each January.
    """
    return range(START_YEAR, _dt.date.today().year + 1)

# Treasury CSV column label -> tenor in years
TENOR_MAP = {
    "1 Mo": 1 / 12, "2 Mo": 2 / 12, "3 Mo": 3 / 12, "4 Mo": 4 / 12,
    "6 Mo": 0.5, "1 Yr": 1.0, "2 Yr": 2.0, "3 Yr": 3.0, "5 Yr": 5.0,
    "7 Yr": 7.0, "10 Yr": 10.0, "20 Yr": 20.0, "30 Yr": 30.0,
}

# Standard tenor grid we analyze on (drops the very short bills for stability)
STD_TENORS = np.array([0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 20.0, 30.0])

_BASE_URL = ("https://home.treasury.gov/resource-center/data-chart-center/"
             "interest-rates/daily-treasury-rates.csv/{year}/all"
             "?type=daily_treasury_yield_curve&field_tdr_date_value={year}"
             "&page&_format=csv")


def _fetch_year(year: int) -> pd.DataFrame:
    url = _BASE_URL.format(year=year)
    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(req, timeout=30, context=ctx).read().decode()
    from io import StringIO
    df = pd.read_csv(StringIO(raw))
    df["Date"] = pd.to_datetime(df["Date"])
    return df.set_index("Date").sort_index()


def load_history(years, force_refresh=False) -> pd.DataFrame:
    """Return a DataFrame indexed by date, columns = tenor (years), values = par yield %.

    Caches each year to data_cache/treasury_<year>.csv. Falls back to cache on
    network failure so the toolkit still runs offline.
    """
    frames = []
    for year in years:
        cache_file = CACHE / f"treasury_{year}.csv"
        df = None
        if not force_refresh and cache_file.exists():
            df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        if df is None:
            try:
                df = _fetch_year(year)
                df.to_csv(cache_file)
            except Exception as e:  # offline / blocked -> use cache if any
                if cache_file.exists():
                    df = pd.read_csv(cache_file, index_col=0, parse_dates=True)
                else:
                    print(f"[data] could not fetch {year} and no cache: {e}")
                    continue
        frames.append(df)

    if not frames:
        raise RuntimeError("No Treasury data available (network + cache both empty).")

    full = pd.concat(frames).sort_index()
    full = full[~full.index.duplicated(keep="last")]

    # Rename to tenor-year columns, keep only mapped tenors present
    cols = {c: TENOR_MAP[c] for c in full.columns if c in TENOR_MAP}
    full = full[list(cols.keys())].rename(columns=cols)
    full = full.reindex(sorted(full.columns), axis=1)
    # Keep only the standard analysis tenors. Dropping the sparse bills
    # (1/2/4-Mo, added at various dates) lets us retain full history before
    # requiring complete curves for PCA.
    keep = [c for c in full.columns if np.any(np.isclose(c, STD_TENORS))]
    full = full[keep]
    full = full.dropna(how="any")  # need complete curves for PCA
    return full


def latest_curve(history: pd.DataFrame):
    """Return (tenors, yields) for the most recent date, on STD_TENORS grid."""
    row = history.iloc[-1]
    src_t = np.array(row.index, dtype=float)
    src_y = row.values.astype(float)
    y = np.interp(STD_TENORS, src_t, src_y)
    return STD_TENORS.copy(), y, history.index[-1]


def curve_change_panel(history: pd.DataFrame, tenors=None) -> np.ndarray:
    """Daily curve *changes* in bp, interpolated onto `tenors` (default STD_TENORS).
    Shape (n_days-1, n_tenors). This is the matrix PCA is fit on."""
    if tenors is None:
        tenors = STD_TENORS
    src_t = np.array(history.columns, dtype=float)
    # interpolate each day's curve onto the standard grid
    grid = np.vstack([np.interp(tenors, src_t, history.iloc[i].values.astype(float))
                      for i in range(len(history))])
    changes_bp = np.diff(grid, axis=0) * 100.0  # %-> bp
    return changes_bp
