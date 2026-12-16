"""Build a reversible sidecar of corrected student inputs. Never edit the raw teacher store."""
from pathlib import Path
import argparse
import collections
import gzip
import json
import tarfile
import sys
import os

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
os.environ["CLAT_STUDENT_PROMPT"]="student-v4"
from clat.env import GOALS, obs_from_sparse, obs_hash
from clat.prompts import student_prompt, sha


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    manifest=json.loads((Path(__file__).resolve().parents[1]/"manifests/dataset.json").read_bytes())
    rows={r["episode_id"]:r for r in manifest}
    counts=collections.Counter()
    output=args.output
    output.parent.mkdir(exist_ok=True,parents=True)
    if output.exists():
        raise FileExistsError(output)
    tmp=output.with_suffix(".partial")
    with tarfile.open(args.archive,mode="r|gz") as t,gzip.open(tmp,"wt",encoding="utf-8") as writer:
        for f in t:
            if not f.isfile() or not f.name.startswith("data/dataset/episodes/") or not f.name.endswith("/steps.jsonl"):
                continue
            eid=f.name.split("/")[-2]
            row=rows.pop(eid)
            counts["episodes"]+=1
            for line in t.extractfile(f):
                d=json.loads(line)
                if d["kind"]!="decision":
                    continue
                counts["decisions"]+=1
                old=d["slm_input"]
                # v4 only changes a previously allowed placement when a creature occupies the front cell.
                if "PLACE_TABLE yes" not in old or " with " not in old.split("In front of you ")[1].splitlines()[0]:
                    continue
                obs=obs_from_sparse(d["observation_before"])
                if obs_hash(obs)!=d["obs_hash"]:
                    raise ValueError(f"{eid} observation hash mismatch")
                new=student_prompt(obs, GOALS[row["goal"]][0])
                if old==new:
                    continue
                if old.replace("PLACE_TABLE yes","PLACE_TABLE no (the cell in front is not free)")!=new:
                    raise ValueError(f"{eid} unexpected prompt delta")
                attempted=d["parsed_action"]=="PLACE_TABLE"
                counts[row["split"]]+=1
                counts["attempted"]+=attempted
                counts["attempted_"+row["split"]]+=attempted
                writer.write(json.dumps(dict(episode_id=eid,step_id=d["step_id"],obs_hash=d["obs_hash"],
                                      split=row["split"],source_prompt_sha=sha(old),student_version="student-v4",
                                      corrected_slm_input=new,attempted_blocked_table=attempted))+"\n")
    if rows:
        raise ValueError("Incomplete source archive")
    tmp.replace(output)
    print(json.dumps(counts,sort_keys=True))


if __name__=="__main__":
    main()
