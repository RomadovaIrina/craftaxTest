"""Policy boundary: decoded observation and previous executed action only."""
from clat.env import ACTION_IDS, CENTER
from clat.explore import ExploredMap, MOVES
from clat.iron import MINING_PICKAXES, GOAL, REFERENCE_GOAL
from clat.rules import _stage
from early_switch import guide

ARMS = ("iron", "known", "search")
DELTAS = {ACTION_IDS[name]: delta for name, delta in MOVES}


class RelativeMap(ExploredMap):
    @staticmethod
    def inside(r, c):
        return True  # no known world origin or bounds


def shift(old, new, action):
    """Compare stay vs commanded translation on identical lit overlap."""
    if action not in DELTAS:
        return (0, 0)
    dr, dc = DELTAS[action]
    score = 0
    for r, row in enumerate(new):
        for c, block in enumerate(row):
            i, j = r + dr, c + dc
            if not (0 <= i < len(old) and 0 <= j < len(row)):
                continue
            if None in (block, old[r][c], old[i][j]):
                continue
            score += int(old[i][j] == block) - int(old[r][c] == block)
    if score == 0:
        return None
    return (dr, dc) if score > 0 else (0, 0)


class Controller:
    def __init__(self, arm):
        assert arm in ARMS
        self.arm = arm
        self.grid = RelativeMap()
        self.prev = None
        self.r = self.c = self.resets = 0
        self.need = None
        self.seen = False

    def decide(self, view, previous_action):
        if self.prev is not None:
            delta = shift(self.prev, view.blocks, previous_action) if view.floor == self.grid.floor else None
            if delta is None:
                self.grid = RelativeMap()
                self.r = self.c = 0
                self.resets += 1
            else:
                self.r += delta[0]
                self.c += delta[1]
        self.prev = view.blocks
        pos = self.r, self.c, view.floor
        self.grid.update(pos, view)
        if view.pickaxe in MINING_PICKAXES:
            goal, need = GOAL, "IRON"
            lit = any(need in row for row in view.blocks)
        else:
            goal = REFERENCE_GOAL
            need, lit = _stage(view, goal, self.grid)
        self.seen = lit or (need == self.need and self.seen)
        self.need = need
        if need != "IRON" and (self.arm == "iron" or need not in ("TREE", "STONE")):
            return goal, None
        route_only = self.seen or (need != "IRON" and self.arm == "known")
        return goal, guide(self.grid, pos, view, need, route_only)
