from pathlib import Path
from types import SimpleNamespace
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from early_switch import decisions, ARMS
from clat.env import ACTION_IDS
from clat.explore import ExploredMap


def setup_state():
    return dict(arms=list(ARMS),grid=ExploredMap(),recent=[])


def tick(s, item=None, tool="none", wood=0, stone=0, offset=3):
    grid=[["GRASS"]*11 for _ in range(9)]
    if item:grid[4][5+offset]=item
    v=SimpleNamespace(blocks=grid,pickaxe=tool,resources=dict(wood=wood,stone=stone),creatures=[])
    pos=(20,20,0)
    s["grid"].update(pos,v)
    return decisions(s,pos,v)


def test_selective_resource_control():
    s=setup_state()
    need, acts=tick(s,"TREE")
    assert need=="TREE" and s["seen"]
    assert acts["tree"]==acts["both"]==ACTION_IDS["RIGHT"]
    assert acts["stone"]==acts["iron"]==None
    need, acts=tick(s,"STONE","wood",wood=2)
    assert need=="STONE" and acts["stone"]==acts["both"]==ACTION_IDS["RIGHT"]
    assert acts["tree"]==acts["iron"]==None
    assert tick(s,"TREE","wood",wood=0,stone=1)[0]=="TREE"


def test_relinquish_and_reset():
    s=setup_state()
    assert all(v is None for v in tick(s,"TREE",offset=1)[1].values())
    assert all(v is None for v in tick(s,"TREE",wood=3)[1].values())
    assert tick(s,None,"wood",wood=2)[0]=="STONE"
    assert not s["seen"]
    assert all(v is None for v in tick(s,"STONE","wood",wood=2,offset=1)[1].values())
    # No remembered table: two wood to place one and one for the upgrade.
    assert tick(s,None,"wood",wood=2,stone=1)[0]=="TREE"
    assert all(v is None for v in tick(s,None,"wood",wood=3,stone=1)[1].values())


def test_iron_gate_identical():
    s=setup_state()
    s.update(pick=10,ore=11)
    assert set(tick(s,"IRON","stone")[1].values())=={ACTION_IDS["RIGHT"]}
    assert set(tick(s,None,"stone")[1].values())=={None}
