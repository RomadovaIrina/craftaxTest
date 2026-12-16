"""Choose a follow-up setting from development-map runs by a fixed rule, so nobody picks by eye.

    python scripts/pick_setting.py --runs DIR [DIR ...] --out choice.json
        the run with the highest overall goal success; a tie goes to the run listed first
    python scripts/pick_setting.py --runs <the fixed-temperature runs and the control run> --out choice.json --state-temperature
        low = best temperature at or below 1, high = best at or above 1 (control counts as 1.0;
        equal scores go to the temperature nearer 1.0, i.e. to the smaller change);
        "skip" is true when both are 1.0 (the rule would be the control arm)

Reads each run's summary.json. The chosen rule is written under "slot" for scripts/evaluate.py --slot-from."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.runs import write_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--state-temperature", action="store_true")
args = ap.parse_args()

runs = []
for d in args.runs:
    s = json.loads((Path(d) / "summary.json").read_text(encoding="utf-8"))
    if "final" in str(s.get("manifest", "")):
        sys.exit(f"{d} was evaluated on {s['manifest']}: settings are never chosen on the final maps")
    runs.append({"dir": str(d), "score": s["goal_sr_overall"], "slot": s.get("slot")})
scores = {r["dir"]: r["score"] for r in runs}


def best(cands):
    return max(cands, key=lambda r: r["score"])  # max keeps the first of equal scores


if args.state_temperature:
    def tau(r):
        slot = r["slot"] or {}
        if slot.get("rule") == "temperature":
            return slot["tau"]
        if slot.get("rule") == "control":
            return 1.0
        sys.exit(f"{r['dir']} is neither a fixed-temperature nor a control run")
    def side(cands):
        return tau(max(cands, key=lambda r: (r["score"], -abs(tau(r) - 1.0))))
    low, high = side([r for r in runs if tau(r) <= 1.0]), side([r for r in runs if tau(r) >= 1.0])
    out = {"slot": {"rule": "state_temperature", "low": low, "high": high}, "skip": low == 1.0 and high == 1.0, "scores": scores}
else:
    b = best(runs)
    if not b["slot"]:
        sys.exit(f"{b['dir']} was not run with a rule")
    out = {"chosen": b["dir"], "slot": b["slot"], "scores": scores}
write_json(args.out, out)
print(json.dumps(out, indent=1))
