import json
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import grpo_goal_queue as q


def test_frozen_balanced_manifests(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(q, "BASE", tmp_path)
    paths = q.manifests()
    before = {name: p.read_bytes() for name, p in paths.items()}
    assert before == {name: p.read_bytes() for name, p in q.manifests().items()}
    seen = {r["map_seed"] for p in (ROOT / "manifests").glob("*.json")
            for r in q.read(p) if p.name != "final_eval.json"}
    for path in paths.values():
        rows = q.read(path)
        assert sorted(Counter(r["goal"] for r in rows).values()) == [20]*5
        seeds = {r["map_seed"] for r in rows}
        assert len(seeds) == 100 and seen.isdisjoint(seeds)
        seen.update(seeds)


def test_lr_selection_uses_only_overall_success():
    arms = {"regular": {"wins": 78, "iron": 5}, "slow": {"wins": 77, "iron": 15}}
    assert q.choose(arms) == "regular"
    arms["slow"]["wins"] = 78
    assert q.choose(arms) == "slow"
    with pytest.raises(ValueError):
        q.choose({"regular": arms["regular"]})


def test_eval_verifies_episode_pairs(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    manifest = Path("manifests/final_eval.json")
    rows = q.read(manifest)
    ckpt = Path("example.pt")
    q.write(tmp_path/"summary.json", dict(student_prompt_version="student-v3", ckpt=str(ckpt),
                                         manifest=str(manifest), n_episodes=100, goal_sr_overall=0.2))
    for row in rows:
        row["goal_reached"] = row["goal"] == "collect_iron"
    def save():
        (tmp_path/"episodes.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    save()
    assert q.verify_eval(tmp_path, manifest, ckpt) == {"wins":20, "iron":20}
    rows[0]["gen_seed"] += 1
    save()
    with pytest.raises(ValueError):
        q.verify_eval(tmp_path, manifest, ckpt)
