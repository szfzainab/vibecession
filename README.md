# 🌫️ The Vibecession

## Is America's economic gloom explained by *inflation psychology*?

[![check](https://github.com/szfzainab/vibecession/actions/workflows/check.yml/badge.svg)](https://github.com/szfzainab/vibecession/actions/workflows/check.yml)
![topic](https://img.shields.io/badge/topic-behavioural%20macro-FF6B6B?style=flat-square)
![data](https://img.shields.io/badge/data-FRED%201978--2026-4FD1C5?style=flat-square)
![python](https://img.shields.io/badge/python-3.10+-F6C453?style=flat-square)

**Syeda Zainab Fatima** · LUMS · data through October 2026

---

### TL;DR

- Since 2022, US consumer sentiment has run **29 points below** what unemployment, income, inflation and interest rates predict. In 2026 the gap reached **41 points**.
- The popular explanation is psychological: people remember old prices, notice groceries and gas more than other prices, and fear future inflation. I tested each idea directly. **None closes more than about 3% of the gap.**
- A model error this large has **no precedent since 1990**. Whatever is driving the gloom, it is not captured by how people have historically reacted to prices.

---

## In three charts

![The vibes gap](charts/1_vibes_gap.png)

The mint line is what a model trained only on **1979–2019** predicts sentiment *should* be, given the economy. It tracks reality closely for forty years, then splits away after 2021. (The predicted spike in early 2021 comes from stimulus cheques, which briefly sent disposable income soaring.)

![Channels](charts/2_channels.png)

![Placebo](charts/3_placebo.png)

---

## The psychology being tested

| Channel | The idea | How I measure it | Gap closed |
|---|---|---|---:|
| **Salience** | People form views of the economy from prices they see often: groceries and petrol ([D'Acunto et al., 2021](https://doi.org/10.1086/713192)) | Year-on-year food CPI and gasoline price inflation | 3.4% |
| **Expectations** | Fear of *future* inflation hurts mood, not just inflation today | Michigan 1-year inflation expectations | 3.4% |
| **Price-level memory (1)** | People compare today's prices with what things *used* to cost, and feel their wages never caught up ([Stantcheva, 2024](https://www.brookings.edu/articles/why-do-we-dislike-inflation/)), so a high price level hurts even after inflation slows | Cumulative 3-year rise in the price level | none (−9%) |
| **Price-level memory (2)** | A reference price that fades slowly, as in reference-dependent preferences (Kahneman & Tversky, 1979) | Price level vs an exponentially fading memory of past prices (24-month half-life) | none (−16%) |
| **All together** | | All of the above | none (−8%) |

*"Gap closed" compares each model's 2022–26 gap with the fundamentals-only gap (−29.2 points). Negative means the channel made the out-of-sample forecast worse.*

## How the test works

1. **Train on the past only.** Fit sentiment on fundamentals (+ one psychological channel) using **June 1979 – December 2019**. Nothing after 2019 is used to fit the model; a test checks this.
2. **Predict 2021–2026 out of sample.** The difference between actual and predicted sentiment is the *vibes gap*.
3. **Placebo.** Repeat for every break year 1990–2015 (train up to that year, predict the next five) to see how wrong the model *normally* is. Pre-COVID 5-year errors range from −12.7 to +8.7 points; the post-2021 gap is −29.2.
4. **Break test.** On the full 1979–2026 sample, holding fundamentals fixed, sentiment is **28.1 points lower after 2021** (HAC s.e. 3.2, t = −8.7).

Fundamentals: unemployment rate, 12-month change in unemployment, real disposable income growth per person, 12-month change in the 30-year mortgage rate, and CPI inflation. Standard errors are Newey–West (HAC) with 12 lags.

## What this does *and does not* show

- ✅ The gap is large, persistent, and unusual by historical standards.
- ✅ Simple, *linear, nationally averaged* versions of the inflation-psychology stories do not explain it.
- ⚠️ It does **not** prove psychology is irrelevant. People may now react to prices *more strongly* than they did before 2020, which a model trained on 1979–2019 cannot see. The inflation of the 1980s was experienced by a different generation ([Malmendier & Nagel, 2016](https://doi.org/10.1093/qje/qjv037)).
- ⚠️ Other candidates are untested here: **partisan polarisation** in how people rate the economy ([Mian, Sufi & Khoshkhou, 2023](https://doi.org/10.1162/rest_a_01056)), more negative news coverage, and **housing affordability** (house *prices*, not just mortgage rates).

## Next steps

- Split sentiment by party, age and income using the Michigan microdata, to test the polarisation and generational-memory channels.
- Allow the price sensitivity to change over time (rolling or state-space coefficients).
- Add housing affordability: the payment on a median home relative to median income.

---

## Reproduce

```bash
git clone https://github.com/szfzainab/vibecession.git && cd vibecession
pip install -r requirements.txt
python scripts/02_run_models.py     # → output/channels.csv, placebo.csv, summary.json
python scripts/03_make_charts.py    # → charts/
pytest                              # 9 checks
python scripts/01_refresh_data.py   # optional: update the data from FRED
```

The repo ships with a snapshot of the eight FRED series (`data/fred_snapshot.csv`), so results reproduce exactly. October 2025 CPI and unemployment were never published because of the US federal government shutdown; those single months are interpolated.

```
vibes/        data.py (load + features) · models.py (gap, placebo, break test) · style.py (chart theme)
scripts/      01_refresh_data · 02_run_models · 03_make_charts
output/       tables and summary.json
charts/       figures
tests/        data integrity and model checks
```
