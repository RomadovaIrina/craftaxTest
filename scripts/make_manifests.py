"""Freeze seed manifests. Usage: python scripts/make_manifests.py [--out manifests]

dataset    1000 episodes, 200 per goal, split 160/20/20 per goal (grouped by map seed)
final_eval 100 episodes, 20 per goal; the first 6 per goal ("core30") are the 30-episode
           zero-shot / basic comparison set. Never used for training or tuning.
dev        50 episodes, 10 per goal, for pilots and every tuning decision.

    python scripts/make_manifests.py --dev-large     writes only manifests/dev_large.json:
dev_large  300 episodes, 60 per goal, same development seed pool, no map shared with dev. Used to
           compare follow-up variants; settings are chosen on dev."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.data import check_manifests, make_manifest, save_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="manifests")
ap.add_argument("--dev-large", action="store_true")
args = ap.parse_args()

if args.dev_large:
    from clat.data import load_json  # noqa: E402
    out = Path(args.out)
    old = [load_json(out / f"{n}.json") for n in ("dataset", "final_eval", "dev")]
    big = make_manifest("dev", 60, rng_seed=1, id_prefix="devL", exclude_map_seeds={r["map_seed"] for r in old[2]})
    check_manifests(*old, big)
    save_json(out / "dev_large.json", big)
    print("dev_large", len(big))
    sys.exit(0)

dataset = make_manifest("dataset", 200, split_counts={"train": 160, "val": 20, "test": 20})
final = make_manifest("final_eval", 20)
for r in final:
    r["core30"] = int(r["episode_id"].rsplit("-", 1)[1]) < 6
dev = make_manifest("dev", 10)
check_manifests(dataset, final, dev)
out = Path(args.out)
for name, man in [("dataset", dataset), ("final_eval", final), ("dev", dev)]:
    save_json(out / f"{name}.json", man)
    print(name, len(man), {s: sum(r["split"] == s for r in man) for s in sorted({r["split"] for r in man})})
print("core30:", sum(r["core30"] for r in final))
