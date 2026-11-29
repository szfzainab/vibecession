"""Fit sentiment models on a training period and measure the out-of-sample "vibes gap"."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

FUNDAMENTALS = ["unemployment", "unemployment_change", "income_growth", "mortgage_rate_change", "inflation"]

CHANNELS = {
    "Fundamentals only": [],
    "+ grocery & gas salience": ["food_inflation", "gas_inflation"],
    "+ inflation expectations": ["expected_inflation"],
    "+ memory: 3-year price rise": ["price_rise_3y"],
    "+ memory: fading reference price": ["price_gap_memory"],
    "+ all psychological channels": ["food_inflation", "gas_inflation", "expected_inflation",
                                     "price_rise_3y", "price_gap_memory"],
}


@dataclass
class GapResult:
    name: str
    fit: sm.regression.linear_model.RegressionResultsWrapper
    gap: pd.Series          # actual minus predicted, out of sample

    def mean_gap(self, start: str, end: str | None = None) -> float:
        return float(self.gap.loc[start:end].mean())


def fit_gap(f: pd.DataFrame, extra: list[str], train=("1979-06", "2019-12"), test_start="2021-01",
            name: str = "") -> GapResult:
    cols = FUNDAMENTALS + extra
    tr = f.loc[train[0]:train[1]].dropna(subset=cols + ["sentiment"])
    fit = sm.OLS(tr.sentiment, sm.add_constant(tr[cols])).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
    te = f.loc[test_start:].dropna(subset=cols + ["sentiment"])
    pred = fit.predict(sm.add_constant(te[cols], has_constant="add"))
    return GapResult(name, fit, te.sentiment - pred)


def channel_table(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, extra in CHANNELS.items():
        r = fit_gap(f, extra, name=name)
        rows.append({"model": name, "train_R2": r.fit.rsquared,
                     "gap_2022_2026": r.mean_gap("2022-01"), "gap_2026": r.mean_gap("2026-01"),
                     "rmse_2021_2026": float(np.sqrt((r.gap ** 2).mean()))})
    t = pd.DataFrame(rows)
    base = t.loc[0, "gap_2022_2026"]
    t["share_of_gap_closed_pct"] = 100 * (1 - t.gap_2022_2026 / base)
    return t


def placebo_gaps(f: pd.DataFrame, horizon_years: int = 5, first: int = 1990, last: int = 2015) -> pd.DataFrame:
    """For each break year Y before COVID: train on data up to Y-1, predict the next `horizon_years`.

    Tells us how large an out-of-sample gap the fundamentals model normally produces.
    """
    rows = []
    for y in range(first, last + 1):
        r = fit_gap(f, [], train=("1979-06", f"{y - 1}-12"), test_start=f"{y}-01")
        g = r.gap.loc[f"{y}-01":f"{y + horizon_years - 1}-12"]
        rows.append({"break_year": y, "mean_gap": g.mean(), "worst_year_gap": g.groupby(g.index.year).mean().min()})
    return pd.DataFrame(rows)


def level_shift(f: pd.DataFrame, start="1979-06", end="2026-12", break_at="2021-01") -> pd.Series:
    """Full-sample regression with a post-2021 dummy: how far has sentiment shifted, holding fundamentals fixed?"""
    d = f.loc[start:end].dropna(subset=FUNDAMENTALS + ["sentiment"]).copy()
    d["post_2021"] = (d.index >= pd.Period(break_at, "M")).astype(float)
    fit = sm.OLS(d.sentiment, sm.add_constant(d[FUNDAMENTALS + ["post_2021"]])).fit(
        cov_type="HAC", cov_kwds={"maxlags": 12})
    return pd.Series({"shift": fit.params["post_2021"], "se": fit.bse["post_2021"], "t": fit.tvalues["post_2021"],
                      "n": int(fit.nobs)})
