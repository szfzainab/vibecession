"""Step 3: draw the three charts in charts/."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

from vibes import style  # noqa: E402
from vibes.data import features  # noqa: E402
from vibes.models import FUNDAMENTALS, fit_gap  # noqa: E402

CH = ROOT / "charts"
CH.mkdir(exist_ok=True)
style.apply()
f = features()
channels = pd.read_csv(ROOT / "output" / "channels.csv")
placebo = pd.read_csv(ROOT / "output" / "placebo.csv")

# 1 ── Actual vs what the economy "should" feel like
base = fit_gap(f, [])
d = f.loc["2014-01":].dropna(subset=FUNDAMENTALS + ["sentiment"])
pred = base.fit.predict(sm.add_constant(d[FUNDAMENTALS], has_constant="add"))
x = d.index.to_timestamp()
fig, ax = plt.subplots(figsize=(8.2, 4.6))
fig.subplots_adjust(top=0.80, bottom=0.12, left=0.07, right=0.97)
ax.plot(x, pred, color=style.MINT, lw=2.2, label="Predicted from jobs, income, inflation & rates")
ax.plot(x, d.sentiment, color=style.CORAL, lw=2.2, label="Actual consumer sentiment")
post = x >= pd.Timestamp("2021-01-01")
ax.fill_between(x[post], d.sentiment[post], pred[post], color=style.CORAL, alpha=0.18, lw=0)
ax.axvline(pd.Timestamp("2020-01-01"), color=style.MUTED, lw=0.8, ls="--")
ax.text(pd.Timestamp("2014-03-01"), 52, "model trained on\n1979–2019 only", color=style.MUTED, fontsize=8.5)
ax.text(pd.Timestamp("2024-03-01"), 83, "the vibes gap", color=style.CORAL, fontsize=10, fontweight="bold")
ax.set_ylabel("Index (1966 = 100)")
ax.legend(loc="lower left", fontsize=9)
style.headline(fig, "Americans feel far worse than the economy would predict",
               "University of Michigan sentiment vs a model fitted on four decades of pre-COVID data")
style.source(fig)
fig.savefig(CH / "1_vibes_gap.png")
plt.close(fig)

# 2 ── Which psychological channel closes the gap?
t = channels.iloc[::-1].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(8.2, 4.4))
fig.subplots_adjust(top=0.80, bottom=0.14, left=0.33, right=0.95)
cols = [style.MUTED if i == len(t) - 1 else style.GOLD for i in range(len(t))]
ax.barh(t.model, t.gap_2022_2026, color=cols, height=0.6)
for i, v in enumerate(t.gap_2022_2026):
    ax.text(v - 0.6, i, f"{v:.1f}", va="center", ha="right", color=style.TEXT, fontsize=9)
ax.set_xlim(t.gap_2022_2026.min() - 6, 0)
ax.set_xlabel("Average gap, 2022–2026 (index points)")
ax.grid(axis="x"), ax.grid(axis="y", visible=False)
style.headline(fig, "No inflation-psychology channel closes the gap",
               "Each bar re-fits the model with an extra channel, then measures the remaining 2022–26 gap")
style.source(fig)
fig.savefig(CH / "2_channels.png")
plt.close(fig)

# 3 ── Placebo: has the model ever been this wrong before?
fig, ax = plt.subplots(figsize=(8.2, 4.4))
fig.subplots_adjust(top=0.80, bottom=0.14, left=0.08, right=0.97)
ax.bar(placebo.break_year, placebo.mean_gap, color=style.MINT, width=0.7, label="Pre-COVID: 5-year average error")
gap = channels.loc[0, "gap_2022_2026"]
ax.bar([2022], [gap], color=style.CORAL, width=0.7, label="2022–2026")
ax.axhline(0, color=style.MUTED, lw=0.8)
ax.text(2022, gap - 0.8, f"{gap:.0f}", ha="center", va="top", color=style.CORAL, fontweight="bold")
ax.set_ylim(gap - 5, 11)
ax.set_xticks(list(range(1990, 2016, 5)) + [2022])
ax.set_ylabel("Actual minus predicted (index points)")
ax.legend(loc="lower left", fontsize=9)
style.headline(fig, "A miss this large has no precedent since 1990",
               "Train on data up to each year, predict the next five; compare with the post-2021 gap")
style.source(fig)
fig.savefig(CH / "3_placebo.png")
plt.close(fig)
print("charts written to", CH)
