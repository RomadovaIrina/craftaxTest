"""Build report.html from recorded artifacts.

    python scripts/build_report.py --inputs configs/report_inputs.json --out report.html

Sections whose artifacts do not exist are rendered as "not run"; nothing is filled in by hand
except the free-text notes in the inputs file (protocol note, RL plan, analysis)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.report import build  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", default="configs/report_inputs.json")
ap.add_argument("--out", default="report.html")
args = ap.parse_args()
inputs = json.loads(Path(args.inputs).read_text(encoding="utf-8"))
for key in ("analysis_html", "rl_plan_html", "protocol_note", "rl_note"):
    v = inputs.get(key)
    if isinstance(v, str) and v.endswith(".html"):
        inputs[key] = Path(v).read_text(encoding="utf-8") if Path(v).exists() else None
print("wrote", build(inputs, args.out))
