"""What the agent has seen so far in an episode, and where unexplored useful terrain lies.

The student prompt shows only the current 9 x 11 view, so the policy itself cannot know where it has
been. ``ExploredMap`` keeps every lit cell of every view at its absolute coordinates (aligned with the
simulator's player position; contents come from the observation only) and proposes one move: back to
a remembered block of the kind the current stage needs, or towards the frontier that would reveal
most. Only open ground is walked on; water, lava and unknown cells are never crossed."""
from __future__ import annotations

from collections import deque

from .env import CENTER, N_COLS, N_ROWS

MAP_ROWS, MAP_COLS = 48, 48  # Craftax world size (checked against the simulator in the tests)
WALKABLE = {"GRASS", "SAND", "PATH"}
MOVES = (("UP", (-1, 0)), ("DOWN", (1, 0)), ("LEFT", (0, -1)), ("RIGHT", (0, 1)))
STONE_WEIGHT = 2  # weighted frontier: every known stone cell within 2 cells counts as two unseen cells


def needed_block(goal: str, wood: int, stone: int, pickaxe_level: int, table_near: bool, table_known: bool) -> str | None:
    """The block the current stage of ``goal`` has to find, or None when nothing needs to be searched
    for (the next step can be done on the spot, or the goal's own chain is finished). Game rules:
    a table costs 2 wood, each pickaxe 1 wood (stone pickaxe also 1 stone) next to a table."""
    wood_for_pick = 1 if table_known else 3
    if goal == "place_table":
        return "TREE" if wood < 2 else None

    def craft():  # what stands between the agent and its next pickaxe, given the materials are counted
        if wood < wood_for_pick:
            return "TREE"
        return "CRAFTING_TABLE" if table_known and not table_near else None

    if pickaxe_level < 1:
        return craft()
    if goal == "make_wood_pickaxe":
        return None
    if goal == "collect_stone":
        return "STONE"
    if pickaxe_level < 2:
        return "STONE" if stone < 1 else craft()
    return "IRON" if goal == "collect_iron" else None


def _inside(r: int, c: int) -> bool:
    return 0 <= r < MAP_ROWS and 0 <= c < MAP_COLS


class ExploredMap:
    inside = staticmethod(_inside)
    def __init__(self):
        self.floor = None
        self.cells: dict[tuple[int, int], str] = {}

    def update(self, pos: tuple[int, int, int], view) -> int:
        """Write the lit cells of ``view`` (player at ``pos`` = row, column, floor). Returns how many
        cells were seen for the first time. A new floor starts an empty map."""
        r0, c0, floor = pos
        if floor != self.floor:
            self.floor, self.cells = floor, {}
        new = 0
        for r in range(N_ROWS):
            for c in range(N_COLS):
                b = view.blocks[r][c]
                cell = (r0 + r - CENTER[0], c0 + c - CENTER[1])
                if b is None or not self.inside(*cell):
                    continue
                new += cell not in self.cells
                self.cells[cell] = b
        return new

    def knows(self, block: str) -> bool:
        return block in self.cells.values()

    def _reach(self, start):
        """Breadth-first over known open ground: cell -> (steps, first move from ``start``)."""
        seen = {start: (0, None)}
        queue = deque([start])
        while queue:
            cur = queue.popleft()
            d, first = seen[cur]
            for name, (dr, dc) in MOVES:
                nxt = (cur[0] + dr, cur[1] + dc)
                if nxt in seen or self.cells.get(nxt) not in WALKABLE:
                    continue
                seen[nxt] = (d + 1, first or name)
                queue.append(nxt)
        return seen

    def step_towards(self, pos: tuple[int, int, int], cells) -> str | None:
        """First move of the shortest known route to the open cell next to any of ``cells`` (absolute
        positions, e.g. of a creature seen now). None if already next to one or none is reachable."""
        reach = self._reach((pos[0], pos[1]))
        beside = {(r + dr, c + dc) for r, c in cells for _, (dr, dc) in MOVES} & reach.keys()
        if not beside:
            return None
        return reach[min(beside, key=lambda cell: (reach[cell][0], cell))][1]

    def first_step(self, pos: tuple[int, int, int], needed: str, weighted: bool,
                   *, explore_if_blocked: bool = False) -> str | None:
        """One of UP / DOWN / LEFT / RIGHT, or None when there is nowhere better to go.
        A remembered ``needed`` block: the nearest open cell next to it, or, if it cannot be stood next
        to, the open cell closest to it. Otherwise the frontier cell (open, with an unseen neighbour)
        with the most unseen cells in the view it would give, per step needed to get there.
        With explore_if_blocked, use the frontier if no known path reaches a target's side."""
        start = (pos[0], pos[1])
        reach = self._reach(start)
        targets = [cell for cell, b in self.cells.items() if b == needed]
        if targets:
            beside = {(t[0] + dr, t[1] + dc) for t in targets for _, (dr, dc) in MOVES} & reach.keys()
            if beside:
                return reach[min(beside, key=lambda cell: (reach[cell][0], cell))][1]
            if not explore_if_blocked:
                def gap(cell):
                    return min(abs(cell[0] - t[0]) + abs(cell[1] - t[1]) for t in targets)
                best = min(reach, key=lambda cell: (gap(cell), reach[cell][0], cell))
                return reach[best][1]  # None when the agent already stands on the best cell
        best, best_key = None, None
        for cell, (d, first) in reach.items():
            if d == 0 or not any(self.inside(cell[0] + dr, cell[1] + dc) and (cell[0] + dr, cell[1] + dc) not in self.cells
                                 for _, (dr, dc) in MOVES):
                continue
            new = sum(self.inside(r, c) and (r, c) not in self.cells
                      for r in range(cell[0] - CENTER[0], cell[0] + CENTER[0] + 1)
                      for c in range(cell[1] - CENTER[1], cell[1] + CENTER[1] + 1))
            stone = 0
            if weighted and needed in ("STONE", "IRON"):
                stone = sum(self.cells.get((r, c)) == "STONE" for r in range(cell[0] - 2, cell[0] + 3)
                            for c in range(cell[1] - 2, cell[1] + 3))
            key = (-(new + STONE_WEIGHT * stone) / (1 + d), d, cell)
            if best_key is None or key < best_key:
                best, best_key = first, key
        return best
