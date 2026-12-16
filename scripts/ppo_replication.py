"""Compare fixed-budget GPT-2 PPO replicas on exactly paired maps. CPU only."""
import argparse
import json
from pathlib import Path
from statistics import median

def load(path):
    return json.loads(path.read_bytes())

def snapshot(ppo, evaluations):
    cfg = load(ppo / "config.json")
    init = load(ppo / "init.json")
    for k in ("out_root", "init_ckpt", "_note"):
        cfg.pop(k, None)
    init.pop("init_ckpt")
    result = {"seed": cfg.pop("seed"), "config": cfg, "init": init, "scores": {}}
    for arm, folder in evaluations.items():
        s = load(folder / "summary.json")
        protocol = {k:s[k] for k in ("student_prompt_version","protocol","gen_cfg","greedy","seed_offset","batch_envs")}
        if result.setdefault("eval",protocol) != protocol:
            raise ValueError("evaluation protocol changed")
        table = {}
        with (folder / "episodes.jsonl").open(encoding="utf-8") as f:
            for line in f:
                e = json.loads(line)
                key = e["episode_id"]
                fields = [e[k] for k in ("goal","map_seed","env_seed","gen_seed")]
                if result.setdefault("maps",{}).setdefault(key,fields) != fields or key in table:
                    raise ValueError("mismatched or duplicate map")
                table[key] = [e["goal_reached"], e["n_steps"]]
        if len(table)!=100 or len(result["maps"])!=100 or sum(x[0] for x in table.values())!=round(s["goal_sr_overall"]*100):
            raise ValueError("incomplete or inconsistent evaluation")
        result["scores"][arm] = table
    return result

def compare(ref, rep):
    for k in ("config","init","eval","maps"):
        if ref[k]!=rep[k]:
            raise ValueError("replication mismatch: "+k)
    if (ref["seed"],rep["seed"])!=(0,1):
        raise ValueError("expected seeds 0 and 1")
    out = ["# GPT-2 PPO on GPT-OSS demonstrations", "",
           "Primary endpoint is last at the 60k budget. Best is the separately dev-selected checkpoint.",
           "Each run uses its own SFT replay. The 100 maps are shared across seeds.",
           "Baseline outcomes differing between hosts: "+str(sum(x[0]!=rep["scores"]["before"][k][0] for k,x in ref["scores"]["before"].items())), "",
           "| Seed | Checkpoint | Goal | N | Before | After | Gained | Lost | Delta (pp) | Median step change on joint wins |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in (ref,rep):
        base=r["scores"]["before"]
        for arm in ("last","best"):
            end=r["scores"][arm]
            for goal in ["all"]+sorted({v[0] for v in r["maps"].values()}):
                keys=[i for i,v in r["maps"].items() if goal=="all" or v[0]==goal]
                a,b=[{i for i in keys if m[i][0]} for m in (base,end)]
                step=median(end[i][1]-base[i][1] for i in a&b) if a&b else "NA"
                values=[r["seed"],arm,goal,len(keys),len(a),len(b),len(b-a),len(a-b),100*(len(b)-len(a))/len(keys),step]
                out.append("| "+" | ".join(map(str,values))+" |")
    return "\n".join(out)+"\n"

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--reference",type=Path)
    ap.add_argument("--root",type=Path,default=Path("."))
    args=ap.parse_args()
    if args.reference:
        root=args.reference
        folders={"before":"gpt2_before","last":"gpt2_after_last","best":"gpt2_after_best"}
        ref=snapshot(root/"ppo/r2_gpt2_ppo_s0",{k:root/"eval"/v for k,v in folders.items()})
        print(json.dumps(ref))
    else:
        root=args.root
        rep=snapshot(root/"ppo/r2_gpt2_ppo_s1",{k:root/"eval"/k for k in ("before","last","best")})
        print(compare(load(root/"seed0.json"),rep))
