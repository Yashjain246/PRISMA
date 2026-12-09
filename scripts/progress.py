"""Update a row of PROGRESS.md: python scripts/progress.py <id> <status> "<key result>" [--current X --next Y --log Z]."""
import argparse
import datetime
import re
from pathlib import Path

P = Path(__file__).resolve().parents[1] / "PROGRESS.md"

ap = argparse.ArgumentParser()
ap.add_argument("id")
ap.add_argument("status")
ap.add_argument("result", nargs="?", default=None)
ap.add_argument("--current")
ap.add_argument("--next")
ap.add_argument("--log")
a = ap.parse_args()
s = P.read_text(encoding="utf-8")
lines = s.splitlines()
for i, ln in enumerate(lines):
    if ln.startswith(f"| {a.id} |"):
        cells = [c.strip() for c in ln.strip("|").split("|")]
        cells[2] = a.status
        if a.result is not None:
            cells[3] = a.result.replace("|", "/")
        lines[i] = "| " + " | ".join(cells) + " |"
        break
else:
    raise SystemExit(f"row {a.id} not found")
s = "\n".join(lines) + "\n"
if a.current:
    s = re.sub(r"## Current subtask\n.*?\n\n", f"## Current subtask\n{a.current}\n\n", s, flags=re.S)
if a.next:
    s = re.sub(r"## Next step\n.*?\n\n", f"## Next step\n{a.next}\n\n", s, flags=re.S)
if a.log:
    s = s.rstrip("\n") + f"\n- {datetime.date.today()}: {a.log}\n"
P.write_text(s, encoding="utf-8")
