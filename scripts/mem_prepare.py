import json,tarfile,gzip,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from clat.env import decode_observation,obs_from_sparse
from clat.memdata import encode_view,labels

def main():
    rows={r['episode_id']:r for r in json.loads(Path("manifests/dataset.json").read_bytes()) if r['split'] in ('train','val')}
    assert len(rows)==900
    out=Path(sys.argv[2])
    with tarfile.open(sys.argv[1],mode='r|gz') as archive,gzip.open(out.with_suffix('.tmp'),'wt',encoding='utf8',compresslevel=3) as w:
        for f in archive:
            if not f.name.startswith('data/dataset/episodes/') or not f.name.endswith('/steps.jsonl'):continue
            key=f.name.split('/')[-2]
            if key not in rows:continue
            row=rows.pop(key)
            events=[]; prompts=[]; actions=[]
            for l in archive.extractfile(f):
                d=json.loads(l)
                if d['kind']!='decision':continue
                assert len(events)==d['step_id']
                events.append(encode_view(decode_observation(obs_from_sparse(d['observation_before'])),row['goal']))
                prompts.append(d['slm_input'])
                actions.append(int(d['executed_action']))
            assert all(0<=a<43 for a in actions)
            print(json.dumps(dict(row=row,z=[e[0] for e in events],p=prompts,a=actions,y=labels(events))),file=w)
    assert not rows
    out.with_suffix('.tmp').replace(out)
    print(out.stat().st_size)
if __name__=="__main__": main()
