"""Compute only paired, complete dev comparisons. One result per training seed."""
import json,sys
from pathlib import Path
from statistics import median

def summary(root,seed):
    rows={}
    for mode in ('random','qr','error'):
        for step in (0,20000,40000,60000):
            file=root/f'{mode}_{seed}_{step}.json'
            if not file.exists():return None
            episodes=json.loads(file.read_text())
            ix={(r['episode_id'],r['map_seed'],r['env_seed'],r['gen_seed']):r for r in episodes}
            assert len(ix)==len(episodes)==60
            assert all(r['goal']=='collect_iron' for r in episodes)
            if rows:assert ix.keys()==rows['random',0].keys()
            rows[mode,step]=ix
    def wins(m,s):
        return {k for k,r in rows[m,s].items() if r['iron']}
    stats={}
    for (mode,step),ix in rows.items():
        stats[f'{mode}_{step}']={k:sum(r[k] for r in ix.values()) for k in ('pick','ore','adjacent','iron','steps')}
    for a,b in [('qr','random'),('error','random'),('qr','error')]:
        u,v=wins(a,60000),wins(b,60000)
        delta=len(u)-len(v)-len(wins(a,0))+len(wins(b,0))
        pairs=[rows[a,60000][i]['steps']-rows[b,60000][i]['steps'] for i in u&v]
        stats[a+'_minus_'+b]=dict(gain_diff_pp=100*delta/60,endpoint_diff_pp=100*(len(u)-len(v))/60,
                                    wins=len(u-v),losses=len(v-u),both=len(pairs),
                                    median_paired_steps=median(pairs) if pairs else None)
    return stats

if __name__=='__main__':
    root=Path(sys.argv[1])
    print(json.dumps({s:summary(root,s) for s in range(3)},indent=2))
