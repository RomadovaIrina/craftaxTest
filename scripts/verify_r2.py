"""Verify original R2 checkpoint exports against logged first decisions on CPU."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from clat.env import CraftaxAdapter
from clat.evaluate import load_policy
from clat.generate import prompt_ids
from clat.ppo import prompt_values, sequence_logprobs_chunked
from clat.prompts import student_prompt


@torch.inference_mode()
def verify(base):
    index = json.loads((ROOT / 'results/checkpoints.json').read_bytes())
    prompts = {}
    scores = {}
    for kind in ('best', 'last'):
        name = f'ppo/r2/{kind}.pt'
        ckpt = base / name
        assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == index[name]['sha256']
        policy, tok, raw = load_policy(ckpt)
        directory = base / 'eval' / ('r2_' + kind)
        counters = json.loads((directory / 'summary.json').read_bytes())['ckpt_counters']
        assert raw['counters'] == counters
        with gzip.open(directory / 'episodes.jsonl.gz') as f:
            episodes = sorted(map(json.loads, f), key=lambda x: x['episode_id'])
        assert len(set(r['episode_id'] for r in episodes)) == len(episodes) == 100
        ps, values, P, R, logs = [], [], [], [], []
        for r in episodes:
            key = r['goal'], r['map_seed'], r['env_seed']
            if key not in prompts:
                env = CraftaxAdapter(*key)
                prompts[key] = student_prompt(env.obs, env.goal_text)
            prompt = prompts[key]
            step = r['steps'][0]
            p = prompt_ids(tok, prompt)
            assert len(p) == step['prompt_tokens']
            ps.append(prompt)
            values.append(step['value'])
            # Only compare likelihoods when the saved text round-trips with the same token count.
            response = tok.encode(step['text'])
            if len(response) == step['response_tokens']:
                P.append(p)
                R.append(response)
                logs.append(step['logp'])
            else:
                print('Different BPE length, log-probability skipped', r['episode_id'])
        v = torch.tensor(prompt_values(policy, tok, ps, batch=4))
        scores[kind] = v
        v_error = (v - torch.tensor(values)).abs()
        print(kind, 'successes', sum(r['goal_reached'] for r in episodes),
              'values', len(v), 'max_abs_error', v_error.max().item(), flush=True)
        assert v_error.max() < 0.001
        assert len(logs) >= 99
        if logs:
            logp, _ = sequence_logprobs_chunked(policy, tok.pad_id, P, R, batch=4)
            err = (logp - torch.tensor(logs)).abs()
            print(kind, 'logp', len(P), 'max_abs_error', err.max().item(),
                  'within_0.001', (err < 0.001).sum().item(), flush=True)
            assert err.max() < 0.001
    assert len(prompts) == 100
    print('max difference in predicted values between checkpoints',
          (scores['best'] - scores['last']).abs().max().item())


if __name__ == '__main__':
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument('--model-dir', type=Path, required=True)
    verify(parser.parse_args().model_dir)
