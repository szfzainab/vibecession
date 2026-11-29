"""Load the FRED snapshot (or refresh it) and build model features.

Series (monthly, FRED ids):
  UMCSENT        University of Michigan consumer sentiment index
  MICH           Michigan median expected inflation, next 12 months (%)
  UNRATE         Unemployment rate (%)
  CPIAUCSL       CPI, all items
  CPIUFDSL       CPI, food
  APU000074714   Average retail price of regular gasoline ($/gallon)
  MORTGAGE30US   30-year fixed mortgage rate (%), monthly average
  A229RX0        Real disposable personal income per capita (chained $)
"""
from __future__ import annotations

from io import StringIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "data" / "fred_snapshot.csv"
SERIES = ["UMCSENT", "MICH", "UNRATE", "CPIAUCSL", "CPIUFDSL", "APU000074714", "MORTGAGE30US", "A229RX0"]


def refresh_from_fred(start: str = "1978-01-01") -> pd.DataFrame:
    """Download the latest data from FRED and overwrite the snapshot."""
    frames = []
    for sid in SERIES:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&fq=Monthly&fam=avg&cosd={start}"
        s = pd.read_csv(StringIO(urlopen(url, timeout=60).read().decode()), index_col=0, na_values=".")
        s.index = pd.to_datetime(s.index).strftime("%Y-%m")
        frames.append(s.iloc[:, 0].rename(sid))
    df = pd.concat(frames, axis=1).rename_axis("date")
    df.to_csv(SNAPSHOT)
    return df


def load() -> pd.DataFrame:
    d = pd.read_csv(SNAPSHOT)
    d.index = pd.PeriodIndex(d.pop("date"), freq="M")
    # The October 2025 CPI and jobs reports were never published (US federal shutdown):
    # fill those single months by linear interpolation.
    for c in ["UNRATE", "CPIAUCSL", "CPIUFDSL"]:
        d[c] = d[c].interpolate(limit=1, limit_area="inside")
    return d


def features(d: pd.DataFrame | None = None) -> pd.DataFrame:
    d = load() if d is None else d.copy()
    lp = np.log(d.CPIAUCSL)
    f = pd.DataFrame(index=d.index)
    f["sentiment"] = d.UMCSENT
    f["expected_inflation"] = d.MICH
    f["unemployment"] = d.UNRATE
    f["unemployment_change"] = d.UNRATE.diff(12)
    f["income_growth"] = 100 * np.log(d.A229RX0).diff(12)
    f["mortgage_rate_change"] = d.MORTGAGE30US.diff(12)
    f["inflation"] = 100 * lp.diff(12)
    # Psychological channels
    f["food_inflation"] = 100 * np.log(d.CPIUFDSL).diff(12)              # salience: groceries
    f["gas_inflation"] = 100 * np.log(d.APU000074714).diff(12)           # salience: the pump
    f["price_rise_3y"] = 100 * lp.diff(36)                               # memory of the old price level
    ref = lp.ewm(halflife=24, adjust=False).mean().shift(1)
    f["price_gap_memory"] = 100 * (lp - ref)                             # price level vs a fading reference point
    return f
