"""Re-run the matched iron panel using the compact weights from the model repository."""
from pathlib import Path
import argparse
import csv
import json
from collections import Counter

import torch

import grpo_spatial60 as job
from grpo_spatial import ROOT, Sampler, sha, save
from grpo_spatial60_report import verify
from check_grpo_spatial60 import replay

WEIGHTS = {
    "sft": "pretrain/gpt2/best.pt",
    "slow_s0": "grpo/slow_s0/last.pt",
    "slow_s1": "grpo/slow_s1/last.pt",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=ROOT / "data/models")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/reproduce/navigation")
    parser.add_argument("--limit", type=int, default=60, choices=range(1,61), metavar="N")
    parser.add_argument("--model", choices=WEIGHTS, action="append")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    panel = ROOT / "results/grpo_sft60.csv"
    manifest = job.read(ROOT / "results/checkpoints.json")
    maps = {}
    with panel.open(encoding="utf-8-sig", newline="") as file:
        for record in csv.DictReader(file):
            eid = record["episode_id"]
            row = dict(id=eid, **{k:int(record[k]) for k in ("map_seed","env_seed","gen_seed")})
            if maps.setdefault(eid, row) != row:
                raise ValueError(f"Unpaired seed for {eid}")
    if len(maps)!=60:
        raise ValueError("Incomplete panel")
    for label in args.model or WEIGHTS:
        filename=WEIGHTS[label]
        path=args.weights / filename
        digest=sha(path)
        if digest != manifest[filename]["sha256"]:
            raise ValueError(f"Checkpoint mismatch: {path}")
        sampler=Sampler(path)
        totals={arm:Counter() for arm in job.ARMS}
        for row in list(maps.values())[:args.limit]:
            dest=args.out / f"{row['id']}_{label}.json"
            if not dest.exists():
                with torch.inference_mode():
                    results=job.play(row, sampler)
                save(dest, dict(row=row,model=label,plan=digest,results=results))
            arms=verify(job.read(dest),row,label,digest)
            for name,run in arms.items():
                replay(row,name,run)
                totals[name].update({k:int(bool(run[k])) for k in ("pick","ore","adjacent","iron")})
            print(row["id"],label,json.dumps(totals),flush=True)


if __name__=="__main__":
    main()
