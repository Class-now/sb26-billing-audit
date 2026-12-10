"""Per-scenario comparison of a results tree against baseline_returns.json."""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
run, policy = Path(sys.argv[1]), sys.argv[2]
base = json.loads((ROOT / "baseline_returns.json").read_text())
rows = []
for f in sorted(run.glob(f"*/*/{policy}/summary.json")):
    key = f"{f.parts[-4]}/{f.parts[-3]}"
    rows.append((key, json.loads(f.read_text())["total_reward"], base[key][policy]))
diffs = [(r - b) / abs(b) * 100 for _, r, b in rows]
for (k, r, b), d in zip(rows, diffs):
    print(f"{k:32s} {r:10.2f} {b:10.2f} {d:+6.1f}%")
print(f"n={len(rows)} mean {st.mean(diffs):+.1f}% median {st.median(diffs):+.1f}% "
      f"min {min(diffs):+.1f}% max {max(diffs):+.1f}% worse in {sum(d < 0 for d in diffs)}")
