from types import SimpleNamespace
import pytest
from clat.env import ACTION_IDS
from clat.explore import ExploredMap
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from spatial import navigate, report, ARMS, fork
import numpy as np


def scene(iron=None, pick="stone"):
    cells=[["GRASS"]*11 for _ in range(9)]
    if iron:
        cells[iron[0]][iron[1]]="IRON"
    return SimpleNamespace(blocks=cells,pickaxe=pick,creatures=[])


def test_lost_ore_and_ablations():
    p=(20,20,0)
    old=((20,24,0),scene((4,9)))
    v=scene()
    h=ExploredMap()
    h.update(*old)
    h.update(p,v)
    recent=[old]+[(p,v)]*7
    assert navigate("visible",h,recent,v,p) is None
    assert navigate("memory",h,recent,v,p)==ACTION_IDS["RIGHT"]
    assert navigate("last8",h,recent,v,p)==ACTION_IDS["RIGHT"]
    assert navigate("last8",h,[(p,v)]*8,v,p) is None
    no_ore=ExploredMap()
    no_ore.update(*old)
    no_ore.update(p,v)
    no_ore.cells[20,28]="OBSTACLE"
    assert navigate("frontier",h,recent,v,p)==navigate("both",no_ore,recent,v,p)
    assert h.cells[20,28]=="IRON"


def test_relinquish_control():
    p=(20,20,0)
    for v in [scene((4,6)),scene((4,8),"wood"),scene((4,8))]:
        if v.blocks[4][8]=="IRON" and v.pickaxe=="stone":
            v.creatures=[SimpleNamespace(row=4,col=6)]
        h=ExploredMap()
        h.update(p,v)
        for arm in ARMS:
            assert navigate(arm,h,[(p,v)],v,p) is None


def test_independent_branches():
    s=dict(env=SimpleNamespace(unlocked=np.zeros(4)),visited=set(),grid=ExploredMap(),actions=[])
    t=fork(s)
    t["env"].unlocked[1]=1
    t["grid"].cells[1,2]="STONE"
    assert not s["env"].unlocked.any() and not s["grid"].cells


def test_paired_prefix():
    rows=[dict(episode_id="a",map_seed=1,env_seed=2,gen_seed=3,pick=1,ore=None,adjacent=None,
               actions=[1,2],arm=k,iron=False,coverage=99,forced=0) for k in ARMS]
    assert report(rows,1)["n"]==1
    rows[-1]["actions"][0]=2
    with pytest.raises(AssertionError):
        report(rows,1)
