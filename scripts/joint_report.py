"""Join the three PPO conditions on exact map, environment and generation keys."""
import json
from pathlib import Path
from statistics import median

def read(path):
    rows=json.loads(path.read_bytes())
    d={(r['episode_id'],r['map_seed'],r['env_seed'],r['gen_seed']):r for r in rows}
    assert len(d)==len(rows)==60 and all(r['goal']=='collect_iron' for r in rows)
    return d

def summary(base,job):
    result=[]
    for seed in range(3):
        for mode in ('error','qr'):
            key=f'{mode}_{seed}'
            for step in (20000,40000,60000):
                paths=[base/f'{key}_0.json',base/f'{key}_{step}.json',
                       job/f'{key}_tune_{step}.json',job/f'{key}_joint_{step}.json']
                if not all(p.exists() for p in paths):continue
                arms=dict(zip(('before','frozen','tune','joint'),map(read,paths)))
                assert all(d.keys()==arms['before'].keys() for d in arms.values())
                wins={k:{i for i,r in d.items() if r['iron']} for k,d in arms.items()}
                stats={k:{q:sum(r[q] for r in d.values()) for q in ('pick','ore','adjacent','iron','steps')} for k,d in arms.items()}
                pairs={}
                for a,b in (('joint','tune'),('joint','frozen'),('tune','frozen')):
                    u,v=wins[a],wins[b]
                    changes=[arms[a][i]['steps']-arms[b][i]['steps'] for i in u&v]
                    pairs[a+'_minus_'+b]=dict(gained=len(u-v),lost=len(v-u),delta_pp=100*(len(u)-len(v))/60,
                                                shared=len(changes),median_steps_delta=median(changes) if changes else None)
                result.append(dict(mode=mode,seed=seed,step=step,stats=stats,pairs=pairs))
    return result

if __name__=='__main__':
    print(json.dumps(summary(Path('transfer'),Path('joint')),indent=2))
