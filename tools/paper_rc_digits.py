"""One-off: give the RC rows of the results table seven-digit scores."""
from pathlib import Path

p = Path("paper/src/sections/results.tex")
t = p.read_text(encoding="utf-8")
rows = {
    r"\textsc{RC} (gas $0.5$)               & 0.00705": r"\textsc{RC} (gas $0.5$)               & 0.0070529",
    r"\textsc{RC} (gas $0.5$, comfort $s{=}1$) & 0.00705": r"\textsc{RC} (gas $0.5$, comfort $s{=}1$) & 0.0070490",
    r"\textsc{RC} (gas $0.5$, comfort $s{=}2$) & 0.00705": r"\textsc{RC} (gas $0.5$, comfort $s{=}2$) & 0.0070500",
    r"\textsc{RC} (gas $0.5$, comfort $s{=}4$) & 0.00705": r"\textsc{RC} (gas $0.5$, comfort $s{=}4$) & 0.0070529",
    r"\textsc{RC} (gas $0.3$, comfort $s{=}2$) & 0.00705": r"\textsc{RC} (gas $0.3$, comfort $s{=}2$) & 0.0070504",
    r"\textsc{RC} rows change only the two objective weights.": r"\textsc{RC} rows change only the two objective weights and are given to seven digits (\textsc{Base} is $0.0070533$).",
}
for a, b in rows.items():
    assert t.count(a) == 1, a
    t = t.replace(a, b)
p.write_text(t, encoding="utf-8", newline="\n")
print("ok")
