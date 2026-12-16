"""Finalize once all matched trajectories exist, without replacing concurrent user edits."""
import hashlib
from pathlib import Path
import subprocess
import sys
import time

root = Path("runs/strict_iron")
report = Path("report.html")
initial = hashlib.sha256(report.read_bytes()).digest()
while len(list(root.glob("iron-*.json"))) < 60:
    if any("Traceback" in p.read_text(errors="replace") for p in root.glob("worker*.err")):
        raise RuntimeError("Inspect worker errors before resuming")
    if all("complete" in (root / f"worker{i}.log").read_text() for i in range(4)):
        raise RuntimeError("Incomplete map set")
    time.sleep(15)
subprocess.run([sys.executable, "scripts/strict_iron.py", "--report"], check=True)
stage = Path("tmp/strict_final.html")
subprocess.run([sys.executable, "scripts/build_report.py", "--inputs", "configs/report_inputs.final.json",
                "--out", str(stage)], check=True)
html = stage.read_text(encoding="utf-8")
assert "Search and route to trees" in html and "privileged localization" in html
if hashlib.sha256(report.read_bytes()).digest() == initial:
    assert report.read_text(encoding="utf-8").split("<h3>Replication without")[0] in html
    stage.replace(report)
    print("report updated")
else:
    print("report changed, saved separately", stage)
