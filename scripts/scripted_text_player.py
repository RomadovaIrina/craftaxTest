"""Wrapper check, NOT a teacher and NOT a result: a hand-written player that reads only the
student prompt TEXT (map rows, "Facing", inventory line) and plays the assigned goals.

If it reaches the goals, the text observation, the facing direction and the action semantics
are consistent with the game and sufficient to solve the tasks. Its episodes are never stored
as demonstrations.

    python scripts/scripted_text_player.py --manifest manifests/dev.json --out runs/wrapper_check/scripted.json
"""
import argparse
import json
import re
import sys
from collections import Counter, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.env import ACTION_IDS, GOALS, CraftaxAdapter  # noqa: E402
from clat.prompts import student_prompt  # noqa: E402

MOVE = {"north": ("UP", (-1, 0)), "south": ("DOWN", (1, 0)), "west": ("LEFT", (0, -1)), "east": ("RIGHT", (0, 1))}
WALK = set(".:_")
WOOD_NEED = {"place_table": 2, "make_wood_pickaxe": 3, "collect_stone": 3, "make_stone_pickaxe": 6, "collect_iron": 6}


def read(text):
    lines = text.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("Local map"))
    grid = lines[i + 1:i + 10]
    inv = next(l for l in lines if l.strip().startswith("Resources:"))
    return {"grid": grid, "facing": re.search(r"Facing (\w+)\.", text).group(1),
            "wood": int(re.search(r"wood (\d+)", inv).group(1)), "stone": int(re.search(r"stone (\d+)", inv).group(1)),
            "pickaxe": re.search(r"pickaxe (\w+)", text).group(1)}


def path_to(grid, targets, dig=False):
    """BFS over walkable cells from the centre; returns the first move toward the nearest cell
    that touches a target character, or ("face", direction) when already touching it."""
    R, C = len(grid), len(grid[0]); r0, c0 = R // 2, C // 2
    ok = WALK | ({"S"} if dig else set())
    seen = {(r0, c0): None}; q = deque([(r0, c0)])
    while q:
        r, c = q.popleft()
        for name, (_, (dr, dc)) in MOVE.items():
            rr, cc = r + dr, c + dc
            if 0 <= rr < R and 0 <= cc < C and grid[rr][cc] in targets:
                if (r, c) == (r0, c0):
                    return ("face", name)
                while seen[(r, c)][0] != (r0, c0):
                    r, c = seen[(r, c)][0]
                return ("go", seen[(r, c)][1])
        for name, (_, (dr, dc)) in MOVE.items():
            rr, cc = r + dr, c + dc
            if 0 <= rr < R and 0 <= cc < C and (rr, cc) not in seen and grid[rr][cc] in ok:
                seen[(rr, cc)] = ((r, c), name); q.append((rr, cc))
    return None


class Player:
    def __init__(self, goal, seed):
        self.goal, self.head, self.t, self.seed = goal, "north", 0, seed

    def explore(self, o, dig):
        g = o["grid"]; r0, c0 = 4, 5
        order = ["north", "east", "south", "west"]
        for k in range(4):
            d = order[(order.index(self.head) + k) % 4]
            dr, dc = MOVE[d][1]; ch = g[r0 + dr][c0 + dc]
            if ch in WALK:
                self.head = d
                return MOVE[d][0]
            if dig and ch == "S":
                self.head = d
                return MOVE[d][0] if o["facing"] != d else "DO"
        return "NOOP"

    def act(self, text):
        o = read(text); g = o["grid"]; self.t += 1
        if self.t % 37 == 0:  # change heading now and then so exploration does not loop
            self.head = ["east", "south", "west", "north"][(self.t // 37 + self.seed) % 4]
        r0, c0 = 4, 5
        fr, fc = r0 + MOVE[o["facing"]][1][0], c0 + MOVE[o["facing"]][1][1]
        front = g[fr][fc]
        near_table = any(g[r][c] == "B" for r in range(r0 - 1, r0 + 2) for c in range(c0 - 1, c0 + 2))

        def use(target, dig=False):
            p = path_to(g, target, dig)
            if p is None:
                return self.explore(o, dig)
            kind, d = p
            if kind == "face":
                return "DO" if o["facing"] == d else MOVE[d][0]
            dr, dc = MOVE[d][1]
            if g[r0 + dr][c0 + dc] == "S":  # tunnelling
                return "DO" if o["facing"] == d else MOVE[d][0]
            return MOVE[d][0]

        def table_then(make):
            if near_table:
                return make
            if o["wood"] >= 2 + 1:  # keep one wood for the tool
                if front in WALK:
                    return "PLACE_TABLE"
                for d, (a, (dr, dc)) in MOVE.items():
                    if g[r0 + dr][c0 + dc] in WALK:
                        return a
            return use("T")

        if self.goal == "place_table":
            if o["wood"] < 2:
                return use("T")
            if front in WALK:
                return "PLACE_TABLE"
            return next((a for a, (dr, dc) in MOVE.values() if g[r0 + dr][c0 + dc] in WALK), "NOOP")
        if o["pickaxe"] == "none":
            if o["wood"] < WOOD_NEED[self.goal] and not near_table:
                return use("T")
            return table_then("MAKE_WOOD_PICKAXE")
        if self.goal == "collect_stone" or (o["pickaxe"] == "wood" and o["stone"] < 1):
            return use("S")
        if o["pickaxe"] == "wood":
            return table_then("MAKE_STONE_PICKAXE")
        return use("i", dig=True)


ap = argparse.ArgumentParser()
ap.add_argument("--manifest", default="manifests/dev.json")
ap.add_argument("--max-steps", type=int, default=500)
ap.add_argument("--out", default="runs/wrapper_check/scripted.json")
args = ap.parse_args()
rows, res = json.load(open(args.manifest)), []
for row in rows:
    env = CraftaxAdapter(row["goal"], row["map_seed"], row["env_seed"], max_steps=args.max_steps)
    pl, acts, changed = Player(row["goal"], row["map_seed"]), Counter(), 0
    while not env.done:
        a = pl.act(student_prompt(env.obs, env.goal_text))
        r = env.step(ACTION_IDS[a]); acts[a] += 1; changed += r.state_changed
    res.append({"episode_id": row["episode_id"], "goal": row["goal"], "goal_reached": env.goal_reached,
                "n_steps": env.t, "state_changed_frac": round(changed / env.t, 3), "terminated_by": r.terminated_by,
                "actions": dict(acts)})
    print(res[-1]["episode_id"], res[-1]["goal_reached"], env.t, r.terminated_by, flush=True)
summary = {g: {"reached": sum(x["goal_reached"] for x in res if x["goal"] == g), "n": sum(x["goal"] == g for x in res)} for g in GOALS}
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
json.dump({"_note": "hand-written text-only player; wrapper check, not a teacher, not a result",
           "manifest": args.manifest, "max_steps": args.max_steps, "summary": summary, "episodes": res},
          open(args.out, "w"), indent=1)
print(json.dumps(summary))
