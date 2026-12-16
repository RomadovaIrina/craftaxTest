"""Summarize paired memory arms from the archived results, without extracting checkpoints."""
import argparse,tarfile,json,statistics
from pathlib import Path

def summarize(path):
    rows={}
    with tarfile.open(path,"r:gz") as t:
        for f in t:
            if not f.name.endswith(".jsonl"):continue
            arm,seed,search=Path(f.name).stem.split("_")
            episodes=[json.loads(line) for line in t.extractfile(f)]
            key=(arm,int(seed),int(search[-1]))
            data={tuple(e[k] for k in ("episode_id","map_seed","env_seed","gen_seed")):e for e in episodes}
            if len(data)!=60 or len(episodes)!=60 or key in rows:
                raise ValueError(f.name)
            rows[key]=data
    print("| Seed | Search | Head | Pick | Seen | Mined | Gained | Lost | Median step change |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for seed in range(3):
        for search in (0,1):
            for arm in ("local","gru","random","memup"):
                d=rows[arm,seed,search]
                ref=rows[arm,seed,0] if search else rows["random",seed,0]
                if d.keys()!=ref.keys() or d.keys()!=rows["local",0,0].keys():
                    raise ValueError("unpaired")
                a,b=[{k for k in m if m[k]["iron"]} for m in (ref,d)]
                delta=[d[k]["steps"]-ref[k]["steps"] for k in a&b]
                measures=[sum(e[k] for e in d.values()) for k in ("pick","ore","iron")]
                print("| "+" | ".join(map(str,[seed,search,arm,*measures,len(b-a),len(a-b),
                      statistics.median(delta) if delta else "NA"]))+" |")
    print("Without search the reference is random future targets. With search it is the same head without search.")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive")
    summarize(p.parse_args().archive)
