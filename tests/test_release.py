"""Lightweight checks for the exact release files. No downloads or accelerators."""
import csv
import gzip
import json
from pathlib import Path
import runpy
import sys
import pytest
from clat.env import obs_hash, obs_to_sparse, obs_from_sparse

ROOT = Path(__file__).resolve().parents[1]


def test_two_episodes_in_one_split_roundtrip_and_tampering(tmp_path, monkeypatch):
    folder = tmp_path / "source"
    for i in range(2):
        eid = f"example-{i}"
        path = folder / "episodes" / eid
        path.mkdir(parents=True)
        meta = dict(episode_id=eid, split="train", goal="place_table", status="complete", map_seed=i,
                    gen_seed=i, env_seed=i, instruction="Place a table", goal_reached=True,
                    source={"id":"example"}, n_steps=1)
        obs = obs_to_sparse([i, 1, 0])
        decision = dict(kind="decision", step_id=0, observation_before=obs, slm_input=eid,
                        raw_response="<reasoning>Craft</reasoning><action>PLACE_TABLE</action>",
                        parse_status="ok", parsed_action=8, executed_action=8,
                        fallback_noop=False, obs_hash=obs_hash(obs_from_sparse(obs)))
        result = dict(kind="outcome", step_id=0, reward_env=1, new_achievements=["PLACE_TABLE"],
                      terminated=True, terminated_by="goal", truncated=False, state_changed=True,
                      next_obs_hash="terminal",goal_reached=True)
        (path / "meta.json").write_text(json.dumps(meta))
        (path / "steps.jsonl").write_text(json.dumps(decision)+"\n"+json.dumps(result)+"\n")
    stats = dict(synthetic=False,n_incomplete=0,split_distribution={"train":2},n_steps=2,
                 n_episodes_complete=2,achievement_sr=[],teacher_ids=["example"],prompt_versions=["v7"],
                 goal_distribution={"place_table":2}, goal_sr_overall=1.,valid_format_rate=1.,protocols=[])
    f = tmp_path / "stats.json"
    f.write_text(json.dumps(stats))
    package = tmp_path / "export"
    monkeypatch.setattr(sys,"argv",["upload_hf.py","--store",str(folder),"--stats",str(f),"--package",str(package)])
    runpy.run_path(str(ROOT / "scripts/upload_hf.py"))
    verify = runpy.run_path(str(ROOT / "scripts/restore_teacher.py"))["verify"]
    verify(package, tmp_path / "restored")
    archive = package / "data/train.jsonl.gz"
    with gzip.open(archive, "rt") as fp:
        rows = list(map(json.loads,fp))
    assert [r["slm_input"] for r in rows] == ["example-0","example-1"]
    rows[0]["observation_before"]["val"][0] += 1
    with gzip.open(archive,"wt") as fp:
        for row in rows:
            fp.write(json.dumps(row)+"\n")
    with pytest.raises(ValueError):
        verify(package)


def test_paired_iron_outcomes_and_common_pickaxe():
    with (ROOT / "results/grpo_sft60.csv").open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==540
    for model,expected in {"sft":[32,33,31],"slow_s0":[28,31,35],"slow_s1":[30,30,34]}.items():
        panels = [[r for r in rows if r["model"]==model and r["arm"]==arm]
                  for arm in ["control","memory","search"]]
        assert [sum(int(r["iron_mined"]) for r in group) for group in panels]==expected
        keys = [{(r["map_seed"],r["env_seed"],r["gen_seed"],r["pick_step"]) for r in g} for g in panels]
        assert keys[0]==keys[1]==keys[2] and len(keys[0])==60
