"""Print a notebook's cells (markdown in full, code truncated) for quick reading.

Usage: python -I tools/nb_dump.py <notebook.ipynb> [--code N] [--grep REGEX]
"""
import argparse
import json
import re
import sys

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--code", type=int, default=15, help="lines of each code cell to show")
ap.add_argument("--md", type=int, default=60, help="lines of each markdown cell to show")
ap.add_argument("--grep", default=None)
a = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
nb = json.load(open(a.path, encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
    lines = src.splitlines()
    if a.grep:
        hits = [(n, l) for n, l in enumerate(lines) if re.search(a.grep, l)]
        for n, l in hits:
            print(f"[{i}:{n}] {l[:220]}")
        continue
    lim = a.md if c["cell_type"] == "markdown" else a.code
    print(f"--- cell {i} {c['cell_type']} ({len(lines)} lines)")
    for l in lines[:lim]:
        print(l[:220])
