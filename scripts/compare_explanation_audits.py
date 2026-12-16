"""Compare two frozen teacher audits. All metrics use the original responses."""
import csv
import json
import re
from collections import Counter
from pathlib import Path
from html import escape

root = Path(__file__).resolve().parents[1]
paths = ["runs/server_100_118/final_v4/audit", "runs/gpt_oss_teacher/audit/explanations"]
names = ["Qwen v4", "GPT-OSS v7"]
goals = ["place_table", "make_wood_pickaxe", "collect_stone", "make_stone_pickaxe", "collect_iron"]
criteria = ["obs_agreement", "action_consistency", "goal_relevance"]


def flag(obs, action):
    direction = dict(LEFT="west", RIGHT="east", UP="north", DOWN="south")
    front = re.search(r"In front of you \((\w+)\): (.*)", obs)
    if action == "NOOP":
        return "NOOP"
    if action in direction and direction[action] == front[1] and re.match(
            r"(tree|stone|iron|water|crafting table|lava|coal|plant)\b", front[2]):
        return "Repeated facing into obstacle"
    if action.startswith(("MAKE_", "PLACE_")) and action+" no" in obs:
        return "Unavailable craft or placement"
    if action == "DO" and re.match(r"(grass|path|crafting table)\b", front[2]) and " with " not in front[2]:
        return "DO on grass, path or table"
    return ""


def read(path):
    sample = [json.loads(s) for s in (path/"sample.jsonl").read_text(encoding="utf-8").splitlines()]
    with (path/"labels_judge.csv").open(encoding="utf-8") as file:
        labels = list(csv.DictReader(file))
    assert len(sample) == len(labels) == len({(s["episode_id"],s["step_id"]) for s in sample}) == 200
    counts = Counter((s["goal"],s["episode_goal_reached"]) for s in sample)
    assert counts == Counter({(g,y):20 for g in goals for y in (True,False)})
    for i, (s,l) in enumerate(zip(sample,labels)):
        assert i == s["audit_id"] == int(l["audit_id"])
        assert all(l[c] in ("0","1") for c in criteria)
        s.update({c:int(l[c]) for c in criteria})
        s["all"] = all(s[c] for c in criteria)
        assert s["all"] or l["note"]
        a = re.search(r"<action>(.*?)</action>",s["response"])[1]
        s["flag"] = flag(s["slm_input"],a)
        s["cap"] = len(re.search(r"<reasoning>(.*?)</reasoning>",s["response"],re.S)[1]) == 240
        s["note"] = l["note"]
    return sample


samples = [read(root/p) for p in paths]
out = root / paths[1]
rows = []
def add(label, condition, denominator=200):
    values = [sum(bool(condition(s)) for s in group) for group in samples]
    rows.append([label, *values, denominator, round(100*(values[1]-values[0])/denominator,1)])


for c in criteria+["all"]:
    add(c,lambda s:s[c])
for g in goals:
    add("Action agreement / "+g,lambda s:s["goal"]==g and s["action_consistency"],40)
for y in [True,False]:
    add("Action agreement / "+("success" if y else "failure"),lambda s:s["episode_goal_reached"]==y and s["action_consistency"],100)
for f in sorted({s["flag"] for group in samples for s in group if s["flag"]}):
    add(f,lambda s:s["flag"]==f)
add("Any mechanical flag",lambda s:s["flag"])
add("Reasoning at 240 characters",lambda s:s["cap"])
add("NOOP at 240 characters",lambda s:s["cap"] and s["flag"]=="NOOP")
with (out/"comparison.csv").open("w",encoding="utf-8",newline="") as file:
    writer=csv.writer(file)
    writer.writerow(["Metric",*names,"n_per_teacher","delta_pp"])
    writer.writerows(rows)
for row in rows:
    print(*row)
with (out/"review.html").open("w",encoding="utf-8") as file:
    file.write('<!doctype html><meta charset="utf-8"><title>Craftax teacher audits</title><style>body{font:16px/1.5 system-ui;max-width:980px;margin:3% auto;padding:12px;color:#182737}summary{cursor:pointer;padding:7px;border-top:1px solid #ccd}pre{white-space:pre-wrap;background:#f1f5f8;padding:12px}p{color:#7a4222}</style><h1>Craftax · Original teacher responses</h1>Scores in order — observation agreement, action consistency, goal relevance. 1 = pass, 0 = fail. Labels by OpenAI Codex.')
    for name,group in zip(names,samples):
        file.write(f'<h2 id="{name.split()[0]}">{name}</h2>')
        for s in group:
            scores = " · ".join(str(s[c]) for c in criteria)
            file.write(f'<details><summary>#{s["audit_id"]} · {s["goal"]} · {scores}</summary><p>{escape(s["note"])}</p><pre>{escape(s["response"])}</pre><pre>{escape(s["slm_input"])}</pre></details>')
