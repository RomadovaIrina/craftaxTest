"""Paired dev outcomes. Skip unfinished arms, never compare partial samples."""
from pathlib import Path
import json
from statistics import median

def completed(root, arm, rows):
    records = {}
    for row in rows:
        path = root / arm / "episodes" / row["episode_id"] / "meta.json"
        if not path.exists():
            return None
        meta = json.loads(path.read_bytes())
        if meta["status"] != "complete":
            return None
        if any(meta[k] != row[k] for k in row) or meta["student_prompt_version"] != "student-v4":
            raise ValueError(f"wrong map, seed or observation format: {path}")
        records[row["episode_id"]] = meta
    return records

def compare(base, variant):
    assert base.keys() == variant.keys()
    solved = lambda group: {k for k,m in group.items() if m["goal_reached"]}
    a,b = solved(base),solved(variant)
    delta = [variant[k]["n_steps"]-base[k]["n_steps"] for k in a & b]
    return dict(n=len(base), before=len(a), after=len(b), gained=sorted(b-a),
                lost=sorted(a-b), both=len(delta), median_step_delta=median(delta) if delta else None)

if __name__ == "__main__":
    root = Path("trial")
    rows = json.loads((root / "dev30.json").read_bytes())
    assert len({r["episode_id"] for r in rows}) == len(rows) == 30
    assert all(r["split"]=="dev" for r in rows)
    arms = {k:completed(root,k,rows) for k in ("control","short","v7_plan","v7_plan_short","plan","memory")}
    out = {}
    for left,right in [("control","v7_plan"), ("short","v7_plan_short"),
                       ("control","short"), ("v7_plan","v7_plan_short"),
                       ("v7_plan_short","plan"), ("plan","memory")]:
        if not arms[left] or not arms[right]:
            continue
        out[left+" -> "+right] = {
            g:compare(*({k:m for k,m in arms[name].items() if g=="all" or m["goal"]==g}
                        for name in (left,right)))
            for g in ["all","collect_stone","make_stone_pickaxe","collect_iron"]}
    print(json.dumps(out,indent=2))
