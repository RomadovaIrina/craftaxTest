from pathlib import Path
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from relative_switch import Controller, shift, ACTION_IDS, GOAL, REFERENCE_GOAL


def frame(offset=None, tool="none"):
    b = [["GRASS"]*11 for _ in range(9)]
    if offset is not None:
        b[4][5+offset] = "TREE"
    return SimpleNamespace(blocks=b, pickaxe=tool, resources=dict(wood=0,stone=0), creatures=[],floor=0)


def test_alignment():
    x,y=frame(-2),frame(-3)
    right=ACTION_IDS["RIGHT"]
    assert shift(x.blocks,y.blocks,right)==(0,1)
    assert shift(x.blocks,x.blocks,right)==(0,0)
    assert shift(y.blocks,x.blocks,ACTION_IDS["LEFT"])==(0,-1)
    c=Controller("known")
    assert c.decide(x,None)==(REFERENCE_GOAL,ACTION_IDS["LEFT"])
    c.decide(y,right)
    assert c.grid.cells[0,-2]=="TREE" and c.c==1


def test_unknown():
    c=Controller("search")
    v=frame()
    assert c.decide(v,None)[1] is not None
    c.decide(v,ACTION_IDS["LEFT"])
    assert c.resets==1
    assert Controller("known").decide(v,None)[1] is None
    assert Controller("iron").decide(frame(3),None)[1] is None
    assert Controller("known").decide(frame(3),None)[1]==ACTION_IDS["RIGHT"]
    assert Controller("search").decide(frame(1),None)[1] is None
    for arm in ["iron","known","search"]:
        assert Controller(arm).decide(frame(tool="stone"),None)[0]==GOAL
