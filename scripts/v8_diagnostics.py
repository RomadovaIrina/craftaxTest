"""Follow-up ablations on the same dev positions. No writes to the original stores."""
from v8_probe import (read,save,R,teacher_system_prompt,load_teacher_template,GOALS,
                      teacher_messages,make_teacher,metrics,ThreadPoolExecutor,STUDENT_PROMPT_VERSION)
from copy import deepcopy
import json

MOVE = """
Decide the immediate move before writing. Start the sentence with the concrete move and explain it using the observation. State a direction for movement. A goal alone is not a reason to wait. NOOP is legal but wastes time while exploring. If the resource is missing, choose a walkable direction to search.
Examples of complete responses in different situations:
<reasoning>I move west to explore because no stone is visible and the west cell is grass.</reasoning>
<action>LEFT</action>
<reasoning>I turn north to face the tree just above me.</reasoning>
<action>UP</action>
<reasoning>I use the adjacent table to craft a wooden pickaxe with my wood.</reasoning>
<action>MAKE_WOOD_PICKAXE</action>
"""

if __name__=="__main__":
    assert STUDENT_PROMPT_VERSION=="student-v4"
    cases=read(R/'cases.json')
    report={}
    for name,cfg_name,key,example in [
        ("v8_move","plan","plan",True), ("v7_plan","control","plan",False),
        ("v7_plan_memory","control","memory",False), ("v7_move","short","plain",True)]:
        cfg=read(R/(cfg_name+'.json'))
        template=load_teacher_template(cfg['protocol']['prompt_version'])
        if example:
            template=template.replace("{response_format}",MOVE+"\n{response_format}")
        def ask(i):
            c=cases[i]
            p=c[key]
            system=teacher_system_prompt(GOALS[c['goal']][0],template)
            tc=deepcopy(cfg["teacher"])
            tc['extra_body']['seed']=81100+i
            answer=make_teacher(tc).respond({"teacher_messages":teacher_messages(system,[],p,0)})
            return dict(index=i,obs_hash=c["obs_hash"],raw=answer.text,
                        **metrics(answer.text,p,240 if cfg_name=="control" else 120))
        dest=R/(name+'.answers.jsonl')
        done={}
        if dest.exists():
            for line in dest.read_text().splitlines():
                row=json.loads(line)
                assert cases[row['index']]['obs_hash']==row['obs_hash']
                done[row['index']]=row
        with dest.open('a', encoding='utf-8') as f,ThreadPoolExecutor(max_workers=2) as pool:
            for d in pool.map(ask,[i for i in range(len(cases)) if i not in done]):
                f.write(json.dumps(d)+"\n")
                f.flush()
                done[d['index']]=d
        report[name]={k:sum(r[k] for r in done.values()) for k in ("valid","noop","cap","no_period","length","impossible")}
        report[name]['n']=len(done)
        save(R/'diagnostics.json',report)
        print(name,report[name],flush=True)
