"""Training-only screen for a gap in visible evidence, not proof of memory use."""
import json
import tarfile
import sys
import re
from collections import Counter
from pathlib import Path

def audit(archive):
    manifest = json.loads((Path(__file__).resolve().parents[1]/"manifests/dataset.json").read_bytes())
    ids = {x["episode_id"] for x in manifest if x["split"]=="train" and x["goal"]=="collect_iron"}
    counts = Counter()
    with tarfile.open(archive,mode="r|gz") as t:
        for f in t:
            if not f.isfile() or not f.name.startswith("data/dataset/episodes/") or not f.name.endswith("/steps.jsonl"):
                continue
            eid=f.name.split("/")[-2]
            if eid not in ids:
                continue
            ids.remove(eid)
            flags={"episodes"}
            last=None
            for line in t.extractfile(f):
                d=json.loads(line)
                if d["kind"]!="decision":
                    continue
                txt=d["slm_input"]
                pick="Equipment: pickaxe stone," in txt
                near=txt.split("Nearest visible: ",1)[1].splitlines()[0]
                seen=bool(re.search(r"(?:^|; )iron ",near))
                if pick:
                    flags.add("pick")
                if seen:
                    flags.add("seen")
                    flags.add("seen_after" if pick else "seen_before")
                    last=d["step_id"]
                elif pick:
                    flags.add("hidden_after_pick")
                    if last is not None:
                        flags.add("seen_then_hidden_with_pick")
                        if d["step_id"]-last>6:
                            flags.add("gap_over_6_with_pick")
                if pick and last is None:
                    flags.add("pick_no_sighting_yet")
            counts.update(flags)
    assert not ids
    return dict(sorted(counts.items()))

if __name__=="__main__":
    print(json.dumps(audit(sys.argv[1]),indent=2))
