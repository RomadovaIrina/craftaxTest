"""Replay fixed, pre-action dev observations and prepare disjoint live stores."""
import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from copy import deepcopy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clat.env import GOALS, ACTION_NAMES, decode_observation, obs_from_sparse
from clat.prompts import (STUDENT_PROMPT_VERSION, teacher_system_prompt, teacher_messages,
                          load_teacher_template, teacher_observation_message, parse_response)
from clat.v8 import Recent, VERSION, user_message
from clat.teacher import make_teacher

ARMS = ("control", "short", "plan", "memory")
EXTRA = ("v7_plan", "v7_plan_short")
R = Path("trial")
HARD = ("collect_stone", "make_stone_pickaxe", "collect_iron")


def read(p):
    return json.loads(Path(p).read_bytes())


def save(p, data):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(p)


def configure(base, arm):
    assert arm in ARMS + EXTRA
    cfg = deepcopy(base)
    cfg.update(manifest=str(R/"dev30.json"), out_root=str(R/arm),
               _note=f"Dev only. Corrected student-v4, {arm}. Exclude from training.")
    cfg["teacher"]["base_url"] = "http://127.0.0.1:8015/v1"
    if arm in EXTRA:
        cfg["protocol"]["inventory_plan"] = True
    if arm not in ("control", "v7_plan"):
        rule = (r'root ::= "<reasoning>" [A-Za-z] [A-Za-z0-9 ,'
                + "'" + r'\-]{0,118} ".</reasoning>\n<action>" action "</action>"')
        cfg["teacher"]["extra_body"]["grammar"] = rule + "\naction ::= " + " | ".join(
            json.dumps(a) for a in ACTION_NAMES)
    if arm in ("plan", "memory"):
        cfg["protocol"].update(prompt_version=VERSION, recent_memory=(arm == "memory"))
    return cfg


def prepare():
    R.mkdir(exist_ok=True)
    rows = [r for r in read("manifests/dev.json") if r["goal"] in HARD]
    assert Counter(r["goal"] for r in rows) == {g:10 for g in HARD}
    cases = []
    rng = random.Random(812)
    for row in rows:
        path = Path("data/pilot/episodes") / row["episode_id"]
        meta = read(path/"meta.json")
        assert all(meta[k] == v for k,v in row.items())
        assert meta["status"] == "complete" and meta["teacher_prompt_version"].endswith("-v7")
        # Six positions per map, chosen without inspecting teacher actions or rewards.
        indices = set(rng.sample(range(meta['n_steps']), min(meta['n_steps'],6)))
        memory = Recent()
        with (path/"steps.jsonl").open(encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                if d['kind'] != 'decision':
                    continue
                obs = obs_from_sparse(d["observation_before"])
                if d['step_id'] in indices:
                    cases.append(dict(eid=row["episode_id"], step=d["step_id"], goal=row["goal"],
                                      obs_hash=d["obs_hash"], plain=teacher_observation_message(obs),
                                      plan=user_message(obs,row["goal"]),
                                      memory=user_message(obs,row["goal"],memory)))
                memory.remember(decode_observation(obs),ACTION_NAMES[d['executed_action']])
    save(R/"dev30.json",rows)
    save(R/"cases.json",cases)
    for arm in ARMS + EXTRA:
        cfg=configure(read('control.json'),arm)
        dest=R/(arm+'.json')
        if dest.exists() and read(dest)!=cfg:
            raise RuntimeError(f"Changed protocol at {dest}")
        save(dest,cfg)
    print("Fixed observations",len(cases),"from",len(rows),"maps",flush=True)


def metrics(text, prompt, cap):
    result=parse_response(text)
    r=text.partition("</reasoning>")[0].partition("<reasoning>")[2]
    action=result.action_name
    return dict(valid=int(result.ok),noop=int(action=="NOOP"),cap=int(len(r)>=cap),
                no_period=int(not r.strip().endswith(".")),length=len(r),
                impossible=int(action in {"PLACE_TABLE","MAKE_WOOD_PICKAXE","MAKE_STONE_PICKAXE"}
                               and action+" no (" in prompt))


def probe():
    cases=read(R/'cases.json')
    results={}
    for arm in ARMS:
        cfg=read(R/(arm+'.json'))
        template=load_teacher_template(cfg['protocol']['prompt_version'])
        def ask(i):
            c=cases[i]
            p=c[arm if arm in ('plan','memory') else "plain"]
            sysmsg=teacher_system_prompt(GOALS[c['goal']][0],template)
            teacher_cfg=deepcopy(cfg["teacher"])
            teacher_cfg["extra_body"]["seed"]=81100+i
            answer=make_teacher(teacher_cfg).respond({"teacher_messages":teacher_messages(sysmsg,[],p,0)})
            return dict(index=i,obs_hash=c["obs_hash"],raw=answer.text,
                        **metrics(answer.text,p,240 if arm=="control" else 120))
        dest=R/(arm+'.answers.jsonl')
        done={}
        if dest.exists():
            for line in dest.read_text().splitlines():
                d=json.loads(line)
                assert d['obs_hash']==cases[d['index']]['obs_hash']
                done[d['index']]=d
        with dest.open('a', encoding='utf-8') as f, ThreadPoolExecutor(max_workers=8) as pool:
            for row in pool.map(ask,[i for i in range(len(cases)) if i not in done]):
                f.write(json.dumps(row)+"\n")
                f.flush()
                done[row['index']]=row
        keys=("valid","noop","cap","no_period","length","impossible")
        results[arm]={k:sum(r[k] for r in done.values()) for k in keys}
        results[arm]['n']=len(done)
        print(arm,results[arm],flush=True)
        save(R/'paired.json',results)
        if results[arm]['valid'] < .95*len(done):
            raise RuntimeError(f"Invalid format rate too high in {arm}")


def summarize(arm):
    c=Counter()
    for row in read(R/'dev30.json'):
        path=R/arm/'episodes'/row['episode_id']
        meta=read(path/'meta.json')
        assert all(meta[k]==v for k,v in row.items()) and meta["status"]=="complete"
        c[row["goal"]]+=int(meta["goal_reached"])
        c['episodes']+=1
        c['won']+=int(meta['goal_reached'])
        seen=set()
        for line in (path/'steps.jsonl').read_text().splitlines():
            d=json.loads(line)
            if d['kind']!='decision':
                c['unchanged']+=int(not d['state_changed'])
                continue
            c['steps']+=1
            c.update(metrics(d['raw_response'],d['slm_input'],240 if arm in ("control","v7_plan","qwen_v7") else 120))
            if row["goal"]=="collect_iron" and 'Equipment: pickaxe stone,' in d['slm_input']:
                seen.add('iron_pick')
                if 'iron ' in d['slm_input'].split('Nearest visible:')[1].split('\n')[0]:
                    seen.add('iron_visible')
                if 'iron (DO mines it)' in d['slm_input']:
                    seen.add('iron_facing')
        c.update(seen)
    save(R/(arm+'.stats.json'),c)
    print(arm,c)


if __name__=="__main__":
    assert STUDENT_PROMPT_VERSION=="student-v4"
    if sys.argv[1]=="prepare": prepare()
    elif sys.argv[1]=="probe": probe()
    elif sys.argv[1]=="stats": summarize(sys.argv[2])
    else: raise SystemExit("prepare | probe | stats ARM")
