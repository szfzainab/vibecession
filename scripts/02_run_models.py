"""Step 2: estimate the vibes gap, test each psychological channel, run the placebo and the break test."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vibes.data import features  # noqa: E402
from vibes.models import channel_table, fit_gap, level_shift, placebo_gaps  # noqa: E402

OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

f = features()
channels = channel_table(f)
placebo = placebo_gaps(f)
shift = level_shift(f)
base = fit_gap(f, [])

channels.round(3).to_csv(OUT / "channels.csv", index=False)
placebo.round(3).to_csv(OUT / "placebo.csv", index=False)
base.gap.rename("gap").to_frame().assign(sentiment=f.sentiment).round(2).to_csv(OUT / "monthly_gap.csv")

summary = {
    "last_month": str(base.gap.index[-1]),
    "gap_2022_2026": round(base.mean_gap("2022-01"), 1),
    "gap_2026": round(base.mean_gap("2026-01"), 1),
    "largest_placebo_5yr_gap": round(float(placebo.mean_gap.abs().max()), 1),
    "largest_placebo_single_year_gap": round(float(placebo.worst_year_gap.min()), 1),
    "level_shift_points": round(float(shift["shift"]), 1),
    "level_shift_se": round(float(shift["se"]), 1),
    "best_channel": channels.iloc[1:].sort_values("share_of_gap_closed_pct").iloc[-1]["model"],
    "best_channel_share_closed_pct": round(float(channels.iloc[1:].share_of_gap_closed_pct.max()), 1),
}
(OUT / "summary.json").write_text(json.dumps(summary, indent=2))
print(channels.round(2).to_string(index=False))
print(json.dumps(summary, indent=2))
