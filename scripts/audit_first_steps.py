"""Rebuild paired observations and validation curves from the released evaluation records."""
import argparse
import csv
import gzip
import json
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clat.env import ACTION_NAMES, CraftaxAdapter, decode_observation
from clat.prompts import describe_surroundings

ROOT = Path(__file__).resolve().parents[1]
DIRECTIONS = {'north': 'UP', 'east': 'RIGHT', 'south': 'DOWN', 'west': 'LEFT'}
DIR = r'\b(north|east|south|west)\b'
TREE = re.compile(r'\b(?:nearest |closest )?tree (?:is )?(?:to (?:the )?)?(?:\d+ )?' + DIR)
MOVE = re.compile(r'\b(?:move|go|walk|step) (?:to (?:the )?)?' + DIR)


def write(name, rows):
    with (ROOT / 'results' / name).open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main(model):
    curves = []
    for arch in ['gpt2', 'hybrid', 'hnet']:
        with (model / 'logs' / 'pretrain' / arch / 'metrics.jsonl').open('rb') as f:
            for line in f:
                record = json.loads(line)
                val = record.get('val')
                if val:
                    curves.append(dict(arch=arch, update=record['update'], bpb=val['bpb'],
                                       action_acc_tf=val['action_acc_tf']))
    write('validation.csv', curves)
    cache, out = {}, []
    tags = json.loads((ROOT / 'results/analysis.json').read_bytes())['runs'].values()
    for tag in tags:
        with gzip.open(model / 'eval' / tag / 'episodes.jsonl.gz') as f:
            for line in f:
                r = json.loads(line)
                key = r['goal'], int(r['map_seed']), int(r['env_seed'])
                if key not in cache:
                    env = CraftaxAdapter(*key)
                    lines = describe_surroundings(decode_observation(env.obs))
                    near = next(s for s in lines if 'Nearest visible:' in s)
                    match = re.search(r'\btree ([^;.]+)', near)
                    cache[key] = re.findall(DIR, match[1]) if match else []
                step = r['steps'][0]
                text = step['text'].partition('</reasoning>')[0].lower()
                action = ACTION_NAMES[int(step['action'])]
                tree, move = set(TREE.findall(text)), set(MOVE.findall(text))
                # Exclude conflicting directions and multi-axis statements.
                unique = len(set(re.findall(DIR, text))) == 1 and step['parse_status'] == 'ok'
                claim = next(iter(tree)) if unique and tree else ''
                intent = next(iter(move)) if unique and move else ''
                out.append(dict(run=tag, episode_id=r['episode_id'], map_seed=key[1], action=action,
                                nearest=' '.join(cache[key]), tree_claim=claim,
                                on_axis=int(claim in cache[key]) if claim else '',
                                move=intent, followed=int(action == DIRECTIONS[intent]) if intent else '',
                                got_wood=int('COLLECT_WOOD' in step['new_achievements'])))
    assert len(cache) == 100 and len(out) == 100 * len(tags)
    write('first_steps.csv', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, required=True)
    main(parser.parse_args().model_dir)
