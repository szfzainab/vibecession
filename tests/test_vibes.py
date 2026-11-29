import numpy as np
import pandas as pd
import pytest

from vibes.data import features, load
from vibes.models import FUNDAMENTALS, channel_table, fit_gap, level_shift, placebo_gaps


@pytest.fixture(scope="module")
def f():
    return features()


class TestData:
    def test_snapshot_covers_1978_to_2026(self):
        d = load()
        assert str(d.index[0]) == "1978-01" and str(d.index.max()) >= "2026-10"

    def test_known_historical_values(self):
        d = load()
        assert d.loc["2022-06", "UMCSENT"] == 50.0      # all-time record low at the time
        assert d.loc["1980-05", "UMCSENT"] == 51.7      # Volcker-era trough
        assert d.loc["2020-04", "UNRATE"] == 14.8       # COVID unemployment peak

    def test_missing_shutdown_month_is_interpolated_not_invented(self):
        d = load()
        cpi = d.loc["2025-09":"2025-11", "CPIAUCSL"]
        assert cpi.notna().all()
        assert cpi.iloc[1] == pytest.approx((cpi.iloc[0] + cpi.iloc[2]) / 2)

    def test_inflation_feature_is_year_on_year_log_change(self, f):
        d = load()
        expected = 100 * np.log(d.loc["2022-06", "CPIAUCSL"] / d.loc["2021-06", "CPIAUCSL"])
        assert f.loc["2022-06", "inflation"] == pytest.approx(expected)


class TestModels:
    def test_model_fits_the_pre_covid_period_well(self, f):
        r = fit_gap(f, [])
        assert r.fit.rsquared > 0.6
        assert abs(r.fit.resid.mean()) < 1e-8

    def test_gap_is_unprecedented_relative_to_placebos(self, f):
        gap = fit_gap(f, []).mean_gap("2022-01")
        placebo = placebo_gaps(f)
        assert gap < -20
        assert gap < 2 * placebo.mean_gap.min()

    def test_no_channel_closes_more_than_a_tenth_of_the_gap(self, f):
        t = channel_table(f)
        assert (t.share_of_gap_closed_pct < 10).all()

    def test_level_shift_recovers_an_injected_shift(self, f):
        """Inject an extra -15 point drop after 2021 and check the break test moves by exactly -15."""
        base = level_shift(f)["shift"]
        g = f.copy()
        g.loc[g.index >= pd.Period("2021-01", "M"), "sentiment"] -= 15
        assert level_shift(g)["shift"] == pytest.approx(base - 15, abs=1e-8)

    def test_out_of_sample_prediction_uses_only_training_data(self, f):
        """Changing post-2020 sentiment must not change the fitted coefficients."""
        g = f.copy()
        g.loc[g.index >= pd.Period("2021-01", "M"), "sentiment"] = 0
        a, b = fit_gap(f, []).fit.params, fit_gap(g, []).fit.params
        assert np.allclose(a.loc[FUNDAMENTALS], b.loc[FUNDAMENTALS])
