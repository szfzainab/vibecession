"""Step 1 (optional): pull the latest months from FRED. The repo ships with a snapshot, so you can skip this."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vibes.data import refresh_from_fred  # noqa: E402

df = refresh_from_fred()
print(f"Snapshot updated: {df.index[0]} to {df.index[-1]}, {len(df)} months")
