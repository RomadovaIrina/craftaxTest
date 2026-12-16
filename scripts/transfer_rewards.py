import gzip,json,tarfile,sys
def extract(archive,source,out):
    rewards=[]
    pending=None
    with gzip.open(source) as rows,tarfile.open(archive,'r|gz') as t:
        for m in t:
            if not m.name.startswith('data/dataset/episodes/') or not m.name.endswith('/steps.jsonl'):continue
            eid=m.name.split('/')[-2]
            if not eid.startswith('dataset-'):continue
            if pending is None:
                line=next(rows,None)
                if line is None:break
                pending=json.loads(line)
            if eid!=pending['row']['episode_id']:continue
            f=t.extractfile(m)
            r=[]
            for j,(p,a) in enumerate(zip(pending['p'],pending['a'],strict=True)):
                d,o=json.loads(next(f)),json.loads(next(f))
                assert d['slm_input']==p and int(d['executed_action'])==a and d['step_id']==o['step_id']==j
                r.append(o['reward_env'])
            assert next(f,None) is None
            rewards.append([pending['row'],pending['a'],r])
            pending=None
    assert len(rewards)==900
    print(len(rewards),sum(len(r) for _,_,r in rewards))
    with gzip.open(out,'wt') as w:json.dump(rewards,w)
if __name__=='__main__':extract(*sys.argv[1:])
