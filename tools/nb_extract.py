"""Dump the code cells of a notebook to a .py file (2026-11-19, sub vs eval policy diff)."""
import json
import sys

nb = json.load(open(sys.argv[1], encoding="utf-8"))
out = []
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code":
        src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
        out.append(f"# ---- cell {i} ----\n{src}\n")
open(sys.argv[2], "w", encoding="utf-8").write("\n".join(out))
print(sys.argv[2], sum(len(x) for x in out))
