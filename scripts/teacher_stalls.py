"""Where do teacher episodes stall? Reads recorded episodes only (CPU, no model).

    python scripts/teacher_stalls.py --store data/teacher/dataset --out runs/diagnostics/teacher_stalls.md

Per goal: how far episodes got (wood, table, pickaxe, stone ...), which actions had no effect and in
which situation (what was in front on DO, wood/table state on craft attempts), the longest runs of
one repeated action, and a few concrete steps with the observation lines and the teacher's response."""
import argparse
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.data import EpisodeStore  # noqa: E402
from clat.env import ACTION_NAMES, GOALS, decode_observation, obs_from_sparse  # noqa: E402
from clat.prompts import describe_surroundings  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--store", required=True)
ap.add_argument("--out", default="runs/diagnostics/teacher_stalls.md")
ap.add_argument("--examples", type=int, default=3)
args = ap.parse_args()
DELTA = {"west": (0, -1), "east": (0, 1), "north": (-1, 0), "south": (1, 0)}
L = ["# Where teacher episodes stall", "", f"Store: `{args.store}`", ""]
by_goal = defaultdict(list)
for ep in EpisodeStore(args.store).iter_complete():
    by_goal[ep["meta"]["goal"]].append(ep)

for goal in GOALS:
    eps = by_goal.get(goal, [])
    if not eps:
        continue
    stage, acts, ineff, do_front, craft, runs, examples = Counter(), Counter(), Counter(), Counter(), Counter(), [], []
    for ep in eps:
        ach = set(ep["meta"]["achievements"])
        mw = ms = 0
        prev, run, best = None, 0, (0, None, 0)
        for st in ep["steps"]:
            v = decode_observation(obs_from_sparse(st["observation_before"]))
            a = ACTION_NAMES[st["executed_action"]]
            mw, ms = max(mw, v.resources["wood"]), max(ms, v.resources["stone"])
            acts[a] += 1
            run = run + 1 if a == prev else 1
            prev = a
            if run > best[0]:
                best = (run, a, st["step_id"])
            if st.get("state_changed") is False:
                ineff[a] += 1
                dr, dc = DELTA.get(v.facing, (0, 0))
                front = v.blocks[4 + dr][5 + dc]
                table = any(v.blocks[r][c] == "CRAFTING_TABLE" for r in range(3, 6) for c in range(4, 7))
                if a == "DO":
                    do_front[f"{front} (pickaxe {v.pickaxe})"] += 1
                if a in ("PLACE_TABLE", "MAKE_WOOD_PICKAXE", "MAKE_STONE_PICKAXE"):
                    craft[f"{a}: wood {min(v.resources['wood'], 3)}{'+' if v.resources['wood'] >= 3 else ''}, "
                          f"stone {min(v.resources['stone'], 1)}, table next {'yes' if table else 'no'}, pickaxe {v.pickaxe}"] += 1
                if len(examples) < 400 and not ep["meta"]["goal_reached"] and a in ("DO", "MAKE_WOOD_PICKAXE", "PLACE_TABLE", "MAKE_STONE_PICKAXE"):
                    examples.append((ep["meta"]["episode_id"], st["step_id"], v, st["raw_response"]))
        runs.append((best[0], best[1], ep["meta"]["episode_id"], best[2], len(ep["steps"])))
        s = "0 no wood" if mw == 0 and "COLLECT_WOOD" not in ach else "1 wood, no table" if "PLACE_TABLE" not in ach else \
            "2 table, no wood pickaxe" if "MAKE_WOOD_PICKAXE" not in ach else "3 wood pickaxe, no stone" if "COLLECT_STONE" not in ach else \
            "4 stone, no stone pickaxe" if "MAKE_STONE_PICKAXE" not in ach else "5 stone pickaxe, no iron" if "COLLECT_IRON" not in ach else "6 iron"
        stage[s + (f" (max wood held {min(mw, 6)})" if s[0] in "01" else "")] += 1
    n, tot = len(eps), sum(acts.values())
    L += [f"## {goal}: reached in {sum(e['meta']['goal_reached'] for e in eps)}/{n}; ended by death {sum(e['meta']['terminated_by'] == 'env' for e in eps)}, "
          f"mean length {sum(len(e['steps']) for e in eps) / n:.0f}", "", "Furthest stage per episode:", ""]
    L += [f"- {k}: {c}" for k, c in sorted(stage.items())]
    L += ["", f"Actions ({tot} steps): " + ", ".join(f"{a} {c} ({100 * ineff[a] / c:.0f}% no effect)" for a, c in acts.most_common(8)), "",
          "DO with no effect, by what was in front: " + (", ".join(f"{k} {c}" for k, c in do_front.most_common(8)) or "none"), "",
          "Place/craft attempts with no effect: " + ("; ".join(f"{k} x{c}" for k, c in craft.most_common(8)) or "none"), "",
          "Longest run of one repeated action: " + "; ".join(f"{r[1]} x{r[0]} from step {r[3]} of {r[4]} ({r[2]})" for r in sorted(runs, reverse=True)[:4]), ""]
    if examples and not all(e["meta"]["goal_reached"] for e in eps):
        L += ["Examples of steps with no effect (failed episodes):", ""]
        step = max(1, len(examples) // args.examples)
        for eid, sid, v, resp in examples[::step][: args.examples]:
            L += [f"**{eid}, step {sid}** — wood {v.resources['wood']}, stone {v.resources['stone']}, pickaxe {v.pickaxe}, "
                  f"health {v.health}, food {v.food}", "", "```", *describe_surroundings(v), "", resp.strip(), "```", ""]
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
