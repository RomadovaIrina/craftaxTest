import copy
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
with patch.dict(os.environ):
    import grpo_spatial60 as job
    import grpo_spatial60_report as analysis
    from clat import env
    from relative_switch import DELTAS


def test_seed_disjointness_and_completeness():
    rows = [dict(id=str(n), map_seed=n) for n in range(60)]
    job.validate_rows(rows, {101})
    for bad in (rows[:59], rows[:-1]+[rows[0]], rows[:-1]+[dict(id="59",map_seed=0)]):
        with pytest.raises(ValueError):
            job.validate_rows(bad, {101})
    with pytest.raises(ValueError, match="overlap"):
        job.validate_rows(rows, {59})
    with pytest.raises(ValueError, match="both|Both"):
        analysis.summarize({m:{} for m in job.MODELS})


def test_forked_actions_match_independent_sampling_and_no_early_interventions(monkeypatch):
    left, right = list(DELTAS)[:2]
    row = dict(id="test",map_seed=88,env_seed=77,gen_seed=66)
    class Fake:
        def __init__(self,goal,m,e,max_steps,end_on_goal):
            assert (goal,m,e,max_steps,end_on_goal) == ("collect_iron",88,77,500,True)
            self.t, self.obs, self.unlocked = 0, (0,0), []
            self.goal_reached = self.done = False

        def step(self, action):
            self.t += 1
            self.obs = (self.t,action)
            self.done = self.t == 3
            return SimpleNamespace(new_achievements=["MAKE_STONE_PICKAXE"] if self.t==1 else [],
                                   terminated_by="env" if self.done else None)

    def proposals(ctl,view,prev):
        return dict(control=None,memory=left if view.t==1 else None,search=right if view.t==1 else None)

    def view(obs):
        return SimpleNamespace(t=obs[0],pickaxe="wood" if obs[0]==0 else "stone",
                               blocks=[["GRASS"]*11 for _ in range(9)])

    def model(obs,rng):
        u = int(torch.randint(0,8,(1,),generator=rng))
        return 0 if obs[0]<2 else (10 + u + obs[1])

    monkeypatch.setattr(env, "CraftaxAdapter", Fake)
    monkeypatch.setattr(env, "decode_observation", view)
    monkeypatch.setattr(job.ref, "moves", proposals)
    results = job.play(row,model)
    for arm,move in zip(job.ARMS,[0,left,right]):
        g = torch.Generator().manual_seed(row["gen_seed"])
        model((0,0),g)
        model((1,0),g)
        assert results[arm]["actions"] == [0,move,model((2,move),g)]
        assert results[arm]["overrides"] == ([[2,0,move]] if move else [])
    rec = dict(plan="p",row=row,model="slow_s0",results=results)
    analysis.verify(rec,row,"slow_s0","p")
    for k in ("gen_seed","env_seed","map_seed"):
        with pytest.raises(ValueError, match="Unpaired"):
            analysis.verify(rec,{**row,k:0},"slow_s0","p")
    modified = copy.deepcopy(rec)
    modified["results"]["memory"]["overrides"][0][0] = 1
    with pytest.raises(ValueError):
        analysis.verify(modified,row,"slow_s0","p")


def test_counts_keep_navigation_and_iron_separate():
    records = {1:dict(pick=9, ore=10, adjacent=None, iron=False, overrides=[]),
               2:dict(pick=9, ore=10, adjacent=11, iron=True, overrides=[[10,1,2]]),
               3:dict(pick=9, ore=None, adjacent=None, iron=False, overrides=[])}
    assert analysis.previous.counts(records) == dict(pick=3,ore=2,adjacent=1,iron=1,changed=1,overrides=1)


def test_summary_counts_wins_losses_and_seen_separately():
    def run(i,win):
        return dict(pick=2,ore=3 if win or i%2 else None,adjacent=5 if win else None,
                    iron=win,steps=6 if win else 30,overrides=[])
    groups = {}
    for model in job.MODELS:
        groups[model] = {i:{"control":run(i,i<23), "memory":run(i,i<24),
                            "search":run(i,1<=i<25 if model=="slow_s0" else i<20)} for i in range(60)}
    panels = analysis.summarize(groups)
    a = panels["slow_s0"]["search_control"]
    b = panels["slow_s1"]["search_control"]
    assert a["n"] == b["n"] == 60
    assert (a["gains"],a["losses"],a["gain_from_unseen"],a["gain_from_seen"]) == ([23,24],[0],[24],[23])
    assert b["gains"] == [] and b["losses"] == [20,21,22]
