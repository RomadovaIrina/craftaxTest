"""Visible-only inputs and offline future labels for the memory ablation."""
from .env import CENTER, GOALS, TOOL_LEVELS
from .explore import needed_block

BLOCKS = ("TREE", "STONE", "IRON", "CRAFTING_TABLE")
DIRS = ("north","south","west","east")

def encode_view(view, goal):
    r,c = CENTER
    wood,stone = view.resources["wood"],view.resources["stone"]
    level = TOOL_LEVELS.index(view.pickaxe)
    where = {k: [] for k in BLOCKS}
    for y,row in enumerate(view.blocks):
        for x,v in enumerate(row):
            if v in where:
                where[v].append((abs(y-r)+abs(x-c),y-r,x-c))
    table=any(max(abs(y),abs(x))<=1 for _,y,x in where["CRAFTING_TABLE"])
    need=needed_block(goal,wood,stone,level,table,table)
    z=[int(goal==g) for g in GOALS]+[int(view.facing==d) for d in DIRS]
    z += [min(wood,4)/4, min(stone,2)/2,level/2,int(table)]
    for k in BLOCKS:
        _,y,x=min(where[k],default=(0,0,0))
        z.extend([int(bool(where[k])),y/4,x/5,int(k==need)])
    return z, need, {k for k in BLOCKS if where[k]}, (tuple(map(tuple,view.blocks)),view.facing,level,tuple(sorted(view.resources.items())))

def labels(events,horizon=16):
    result=[]
    for i,(_,need,seen,sig) in enumerate(events):
        future=events[i+1:i+1+horizon]
        # Omit censored negatives at the end of an episode.
        found=any(need in nxt[2] for nxt in future)
        repeat=any(nxt[3]==sig for nxt in future)
        full=len(future)==horizon
        result.append([int(found) if need and need not in seen and (full or found) else -1,
                       int(repeat) if full or repeat else -1])
    return result
