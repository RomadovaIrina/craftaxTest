import copy
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from unittest.mock import patch
with patch.dict(os.environ):
    import grpo_spatial as job
    import grpo_spatial_report as analysis
    from relative_switch import Controller, ACTION_IDS


def frame(tool="stone", ore=0):
    blocks = [["GRASS"] * 11 for _ in range(9)]
    if ore:
        blocks[4][5+ore] = "IRON"
    return SimpleNamespace(blocks=blocks, pickaxe=tool, floor=0, creatures=[],
                           resources={"stone":0,"wood":0})


def test_observation_only_interventions():
    ctl = Controller("iron")
    assert not any(job.moves(ctl, frame("wood", 3), None).values())
    assert job.moves(ctl, frame(ore=3), ACTION_IDS["DO"]) == {
        "control":None, "memory":ACTION_IDS["RIGHT"], "search":ACTION_IDS["RIGHT"]}
    assert not any(job.moves(Controller("iron"), frame(ore=-1), None).values())
    m = job.moves(Controller("iron"), frame(), None)
    assert m["memory"] is None and m["control"] is None and m["search"] in analysis.MOVES


def test_prefix_rng_and_fork_are_independent():
    a = torch.Generator().manual_seed(887)
    b = torch.Generator().manual_seed(887)
    for n in (0, 27, 38, 55, 1024):
        torch.rand(n, generator=a, dtype=torch.float64)
        for _ in range(n):
            torch.rand(1, generator=b, dtype=torch.float64)
        assert torch.equal(a.get_state(), b.get_state())
    s = dict(controller=Controller("iron"), actions=[2], overrides=[],
             env=SimpleNamespace(unlocked=[False]), rng=a)
    branch = job.fork(s)
    branch["env"].unlocked[0] = True
    branch["controller"].grid.cells[0,0] = "STONE"
    branch["actions"].append(1)
    torch.rand(1, generator=branch["rng"])
    assert s["env"].unlocked == [False] and not s["controller"].grid.cells
    assert s["actions"] == [2] and torch.equal(s["rng"].get_state(), b.get_state())


def test_paired_iron_and_step_deltas():
    a = {i:dict(iron=i in [1,2], steps=10*i) for i in [1,2,3,4]}
    b = {i:dict(iron=i in [2,3,4], steps=12*i) for i in [1,2,3,4]}
    d = analysis.compare(a, b)
    assert d["gains"] == [3,4] and d["losses"] == [1]
    assert d["common"] == 1 and d["median_step_delta"] == 4
    with pytest.raises(ValueError):
        analysis.compare(a, {1:b[1]})


def test_mixed_seeds_and_premature_interventions_rejected():
    key = ["collect_iron", 1, 2, 3]
    case = dict(id="c", models={"sft":dict(key=key, pick=1, won=False, log=[[1],[2]])})
    row = dict(actions=[1,2], overrides=[], steps=2, iron=False, pick=1, ore=None, adjacent=None)
    rec = dict(plan="p", id="c", model="sft", key=key, results={k:copy.deepcopy(row) for k in job.ARMS})
    analysis.verify(rec, "p", case, "sft")
    with pytest.raises(ValueError, match="Unpaired"):
        analysis.verify(dict(rec, key=key[:-1]+[4]), "p", case, "sft")
    rec["results"]["memory"].update(overrides=[[1,1,2]], actions=[2,2])
    with pytest.raises(ValueError, match="Invalid override"):
        analysis.verify(rec, "p", case, "sft")
