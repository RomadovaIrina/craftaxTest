"""Compare evaluations of the same manifest, one or more variants against a base run.

    python scripts/compare_runs.py --base runs/x/ctrl --variant runs/x/tau05 runs/x/front --out runs/x/compare.md

Each directory holds the episodes.jsonl written by scripts/evaluate.py. Reports goal success with the
maps gained and lost, steps to goal on maps both solve, and episode length on failures (clat.compare)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.compare import paired, render  # noqa: E402
from clat.runs import read_jsonl, write_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--variant", required=True, nargs="+")
ap.add_argument("--out", required=True, help="Markdown file; the numbers are also written next to it as .json")
args = ap.parse_args()

base = read_jsonl(Path(args.base) / "episodes.jsonl")
texts, numbers = [], {}
for v in args.variant:
    d = paired(base, read_jsonl(Path(v) / "episodes.jsonl"))
    numbers[Path(v).name] = d
    texts.append(render(Path(args.base).name, Path(v).name, d))
out = Path(args.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(texts), encoding="utf-8")
write_json(out.with_suffix(".json"), {"base": Path(args.base).name, "variants": numbers})
print(texts[0].split("## Steps")[0])
