"""Where iron-goal episodes are lost: per-episode facts and summary tables (CPU, no model).

A step is reduced to a ``Tick`` (what was visible before the action, the action, its outcome).
Teacher ticks come from the observations recorded in the episode store. Student evaluations
record actions but not observations, so their ticks are recovered by replaying the episode from
``(map_seed, env_seed, actions)`` and checking every recorded outcome; a replay that differs
raises ``ReplayMismatch`` and the episode is left out, never reported with guessed observations.

"Iron seen" = a lit IRON cell in the 9x11 view; "next to iron" = IRON in one of the four
neighbouring cells; "facing iron" = IRON in the cell in front. The state at the end is read from
the observation before the last action (the teacher store keeps no later one). "A need at 0" and
"hostile creature within 2 cells" are proxies for the cause of death, not the cause itself."""
from __future__ import annotations

import statistics
from dataclasses import dataclass

from .data import ReplayMismatch
from .env import ACTION_NAMES, CENTER, CraftaxAdapter, decode_observation, obs_from_sparse

GOAL, REFERENCE_GOAL = "collect_iron", "make_stone_pickaxe"
DELTA = {"west": (0, -1), "east": (0, 1), "north": (-1, 0), "south": (1, 0)}
STAGE_ACHIEVEMENTS = ["COLLECT_WOOD", "PLACE_TABLE", "MAKE_WOOD_PICKAXE", "COLLECT_STONE", "MAKE_STONE_PICKAXE",
                      "COLLECT_IRON"]  # stage k = the first k of these are unlocked
STAGE_NAMES = ["no wood", "wood, no table", "table, no wood pickaxe", "wood pickaxe, no stone",
               "stone, no stone pickaxe", "stone pickaxe, no iron", "iron"]
MINING_PICKAXES = ("stone", "iron", "diamond")


def iron_dev_rows(rows: list[dict]) -> list[dict]:
    """Select the fixed 60 iron episodes from the large development manifest."""
    selected = [r for r in rows if r["goal"] == GOAL]
    if (len(selected) != 60 or len({r["episode_id"] for r in selected}) != 60 or
            len({r["map_seed"] for r in selected}) != 60 or any(r["split"] != "dev" for r in selected)):
        raise ValueError("expected 60 distinct iron maps from the large development manifest")
    return selected


@dataclass
class Tick:
    blocks: list  # 9x11 block names before the action; None = unlit
    facing: str
    pickaxe: str
    health: int
    food: int
    drink: int
    energy: int
    hostile_near: bool  # a hostile creature within 2 cells (either axis)
    action: str
    changed: bool  # did the action change position, direction, inventory or map
    new: list  # achievements unlocked by this action


def tick_from_view(view, action_id: int, changed: bool, new) -> Tick:
    r0, c0 = CENTER
    hostile = any(e.cls in (0, 2) and max(abs(e.row - r0), abs(e.col - c0)) <= 2 for e in view.creatures)
    return Tick(blocks=view.blocks, facing=view.facing, pickaxe=view.pickaxe, health=view.health, food=view.food,
                drink=view.drink, energy=view.energy, hostile_near=hostile, action=ACTION_NAMES[int(action_id)],
                changed=bool(changed), new=list(new))


def ticks_from_store_episode(ep: dict) -> list[Tick]:
    """Teacher episode as loaded by ``EpisodeStore.load_episode`` (observations are recorded)."""
    return [tick_from_view(decode_observation(obs_from_sparse(s["observation_before"])), s["executed_action"],
                           s["state_changed"], s["new_achievements"]) for s in ep["steps"]]


def ticks_from_replay(ep: dict, protocol: dict) -> list[Tick]:
    """Student episode as written by ``scripts/evaluate.py``: replay it and verify every outcome."""
    eid = ep["episode_id"]
    env = CraftaxAdapter(ep["goal"], ep["map_seed"], ep["env_seed"], max_steps=protocol["max_steps"],
                         end_on_goal=protocol["end_on_goal"])
    ticks = []
    for t, s in enumerate(ep["steps"]):
        if env.done:
            raise ReplayMismatch(f"{eid}: the replay ended at step {t}, the record has {len(ep['steps'])} steps")
        view = decode_observation(env.obs)
        res = env.step(s["action"])
        got = (list(res.new_achievements), bool(res.state_changed), bool(res.terminated))
        want = (list(s["new_achievements"]), bool(s["state_changed"]), bool(s["terminated"]))
        if got != want:
            raise ReplayMismatch(f"{eid} step {t}: replayed (achievements, changed, terminated) {got} != recorded {want}")
        ticks.append(tick_from_view(view, s["action"], res.state_changed, res.new_achievements))
    if not env.done:
        raise ReplayMismatch(f"{eid}: the record stops after {len(ticks)} steps but the replayed episode goes on")
    if sorted(env.unlocked_achievements()) != sorted(ep["achievements"]) or env.goal_reached != bool(ep["goal_reached"]):
        raise ReplayMismatch(f"{eid}: replayed achievements {env.unlocked_achievements()} != recorded {ep['achievements']}")
    return ticks


def _iron_cells(blocks) -> list[tuple[int, int]]:
    return [(r, c) for r, row in enumerate(blocks) for c, b in enumerate(row) if b == "IRON"]


def _front(t: Tick):
    dr, dc = DELTA.get(t.facing, (0, 0))
    return t.blocks[CENTER[0] + dr][CENTER[1] + dc] if (dr, dc) != (0, 0) else None


def _longest_run(ticks: list[Tick]) -> list:
    best, prev, run = [0, None], None, 0
    for t in ticks:
        run = run + 1 if t.action == prev else 1
        prev = t.action
        if run > best[0]:
            best = [run, t.action]
    return best


def craft_step(new_per_step) -> int | None:
    """Index of the step that unlocked MAKE_STONE_PICKAXE, from the per-step new achievements."""
    return next((i for i, new in enumerate(new_per_step) if "MAKE_STONE_PICKAXE" in new), None)


def episode_facts(ticks: list[Tick], goal_reached: bool, ended: str) -> dict:
    """Facts for one iron-goal episode. ``ended`` is "goal", "env" (death) or "truncated"."""
    r0, c0 = CENTER
    unlocked = {a for t in ticks for a in t.new}
    stage = 0
    while stage < len(STAGE_ACHIEVEMENTS) and STAGE_ACHIEVEMENTS[stage] in unlocked:
        stage += 1
    t_craft = craft_step([t.new for t in ticks])
    t_iron = next((i for i, t in enumerate(ticks) if "COLLECT_IRON" in t.new), None)
    before = ticks if t_craft is None else ticks[: t_craft + 1]
    after = None
    if t_craft is not None:
        tail = ticks[t_craft + 1:]  # observations in which the stone pickaxe exists
        sightings = [_iron_cells(t.blocks) for t in tail]
        dists = [abs(r - r0) + abs(c - c0) for cells in sightings for r, c in cells]
        first = next((i for i, cells in enumerate(sightings, t_craft + 1) if cells), None)
        after = {
            "steps": len(tail), "no_effect": sum(not t.changed for t in tail), "longest_run": _longest_run(tail),
            "saw_iron": bool(dists), "first_iron_tick": first, "min_dist": min(dists) if dists else None,
            "next_to_iron": any(d == 1 for d in dists),
            "facing_iron": any(_front(t) == "IRON" for t in tail),
            "do_facing_iron": sum(t.action == "DO" and _front(t) == "IRON" and t.pickaxe in MINING_PICKAXES for t in tail),
        }
    last = ticks[-1] if ticks else None
    end = None if last is None else {
        "health": last.health, "food": last.food, "drink": last.drink, "energy": last.energy,
        "need_zero": min(last.food, last.drink, last.energy) == 0, "hostile_near": last.hostile_near}
    return {"n_steps": len(ticks), "goal_reached": bool(goal_reached), "ended": ended, "stage": stage,
            "t_craft": t_craft, "t_iron": t_iron, "crafted": t_craft is not None, "mined": t_iron is not None,
            "saw_iron_before_craft": any(_iron_cells(t.blocks) for t in before), "after": after, "end": end}


def _median(xs):
    return statistics.median(xs) if xs else None


def funnel_summary(facts: list[dict]) -> dict:
    crafted = [f for f in facts if f["crafted"]]
    seen = [f for f in crafted if f["after"]["first_iron_tick"] is not None]
    mined = [f for f in facts if f["mined"]]
    return {
        "episodes": len(facts),
        "crafted": len(crafted),
        "seen_after_craft": len(seen),
        "mined": len(mined),
        "median_steps_to_craft": _median([f["t_craft"] + 1 for f in crafted]),
        "median_steps_craft_to_sight": _median([f["after"]["first_iron_tick"] - f["t_craft"] - 1
                                              for f in seen]),
        "median_steps_sight_to_mine": _median([f["t_iron"] + 1 - f["after"]["first_iron_tick"]
                                             for f in seen if f["mined"]]),
    }


def summarize(facts: list[dict]) -> dict:
    """Counts over the iron-goal episodes of one source; ``tail`` = crafted a stone pickaxe, did not mine iron."""
    tail = [f for f in facts if f["crafted"] and not f["mined"]]
    never = [f for f in facts if not f["crafted"]]
    return {
        "n": len(facts), "crafted": sum(f["crafted"] for f in facts), "mined": sum(f["mined"] for f in facts),
        "stages": {STAGE_NAMES[k]: sum(f["stage"] == k for f in facts) for k in range(len(STAGE_NAMES))},
        "reached": {"wood_pickaxe": sum(f["stage"] >= 3 for f in facts), "stone": sum(f["stage"] >= 4 for f in facts),
                    "stone_pickaxe": sum(f["stage"] >= 5 for f in facts), "iron": sum(f["stage"] >= 6 for f in facts)},
        "t_craft_median": _median([f["t_craft"] for f in facts if f["crafted"]]),
        "n_steps_median": _median([f["n_steps"] for f in facts]),
        "ended": {k: sum(f["ended"] == k for f in facts) for k in ("goal", "env", "truncated")},
        "not_crafted": {"n": len(never), "saw_iron": sum(f["saw_iron_before_craft"] for f in never),
                        "need_zero": sum(bool(f["end"] and f["end"]["need_zero"]) for f in never),
                        "n_steps_median": _median([f["n_steps"] for f in never])},
        "tail": {
            "n": len(tail),
            "never_saw_iron": sum(not f["after"]["saw_iron"] for f in tail),
            "saw_not_next": sum(f["after"]["saw_iron"] and not f["after"]["next_to_iron"] for f in tail),
            "next_not_mined": sum(f["after"]["next_to_iron"] for f in tail),
            "faced_iron": sum(f["after"]["facing_iron"] for f in tail),
            "saw_iron_before_craft": sum(f["saw_iron_before_craft"] for f in tail),
            "steps_median": _median([f["after"]["steps"] for f in tail]),
            "steps_total": sum(f["after"]["steps"] for f in tail),
            "no_effect_steps": sum(f["after"]["no_effect"] for f in tail),
            "longest_run_median": _median([f["after"]["longest_run"][0] for f in tail]),
            "need_zero": sum(bool(f["end"] and f["end"]["need_zero"]) for f in tail),
            "hostile_near": sum(bool(f["end"] and f["end"]["hostile_near"]) for f in tail),
            "died": sum(f["ended"] == "env" for f in tail),
        },
    }


def summarize_reference(rows: list[dict]) -> dict:
    """Episodes of the make_stone_pickaxe goal: rows of {"t_craft": int | None, "n_steps": int}."""
    return {"n": len(rows), "crafted": sum(r["t_craft"] is not None for r in rows),
            "t_craft_median": _median([r["t_craft"] for r in rows if r["t_craft"] is not None])}


def _n(v):
    return "-" if v is None else (f"{v:g}" if isinstance(v, float) else str(v))


def _pct(a, b):
    return "-" if not b else f"{100 * a / b:.0f}%"


def render(sources: list[dict], student_maps: str = "final") -> str:
    """Markdown report. Each source: {"name", "iron": summarize(...), "reference": summarize_reference(...), "excluded": [...]}."""
    L = ["# Where iron-goal episodes are lost", "",
         ("Description only. Student rows are episodes on the final maps: nothing here may be used to choose a "
          "setting or a checkpoint." if student_maps == "final" else
          "Student rows are episodes on development maps.") + " \"Iron seen\" is a lit iron cell in the 9x11 view; \"next to iron\" is iron in one "
         "of the four neighbouring cells. The state at the end is read from the observation before the last action; "
         "\"a need at 0\" (food, drink or energy) and \"hostile creature within 2 cells\" are proxies for the cause "
         "of death.", "",
         "## How far iron-goal episodes get", "",
         "| Source | Episodes | Wood pickaxe | Stone | Stone pickaxe | Iron mined | Ended by death | Median length |",
         "|---|---|---|---|---|---|---|---|"]
    for s in sources:
        i, r = s["iron"], s["iron"]["reached"]
        L.append(f"| {s['name']} | {i['n']} | {r['wood_pickaxe']} | {r['stone']} | {r['stone_pickaxe']} | {r['iron']} | "
                 f"{i['ended']['env']} | {_n(i['n_steps_median'])} |")
    L += ["", "## Crafted a stone pickaxe and did not mine iron", "",
          "| Source | Episodes | Never saw iron afterwards | Saw iron, never next to it | Next to iron, did not mine | "
          "Had seen iron before crafting | Median steps after crafting | Steps with no effect | "
          "Median longest repeated action | A need at 0 at the end | Hostile creature within 2 cells at the end |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in sources:
        t = s["iron"]["tail"]
        L.append(f"| {s['name']} | {t['n']} | {t['never_saw_iron']} | {t['saw_not_next']} | {t['next_not_mined']} | "
                 f"{t['saw_iron_before_craft']} | {_n(t['steps_median'])} | {_pct(t['no_effect_steps'], t['steps_total'])} | "
                 f"{_n(t['longest_run_median'])} | {t['need_zero']} | {t['hostile_near']} |")
    L += ["", "## Stone pickaxe crafted, by goal text", "",
          "Crafting the stone pickaxe is the same task under both goals (on different maps), so the two rates "
          "should be close if the goal text made no difference.", "",
          "| Source | Iron goal | Stone-pickaxe goal | Median crafting step, iron goal | Median crafting step, stone-pickaxe goal |",
          "|---|---|---|---|---|"]
    for s in sources:
        i, ref = s["iron"], s["reference"]
        L.append(f"| {s['name']} | {i['crafted']}/{i['n']} | {ref['crafted']}/{ref['n']} | {_n(i['t_craft_median'])} | "
                 f"{_n(ref['t_craft_median'])} |")
    L += ["", "## Never crafted a stone pickaxe (iron goal)", "",
          "| Source | Episodes | Saw iron at some point | A need at 0 at the end | Median length |", "|---|---|---|---|---|"]
    for s in sources:
        n = s["iron"]["not_crafted"]
        L.append(f"| {s['name']} | {n['n']} | {n['saw_iron']} | {n['need_zero']} | {_n(n['n_steps_median'])} |")
    L += ["", "## Furthest stage, iron goal", ""]
    for s in sources:
        L.append(f"- **{s['name']}**: " + "; ".join(f"{k} {v}" for k, v in s["iron"]["stages"].items()))
    excluded = [(s["name"], e) for s in sources for e in s["excluded"]]
    if excluded:
        L += ["", "## Episodes left out", "",
              "Their replay did not reproduce the recorded outcomes, so their observations are unknown.", ""]
        L += [f"- {name}: {e}" for name, e in excluded]
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- search after crafting

def search_after_craft(ep: dict) -> dict | None:
    """How an iron-goal episode moved after MAKE_STONE_PICKAXE, from the recorded ``pos`` of every step
    (position after the step). ``revisits`` = moves onto a position already occupied since crafting;
    ``max_distance`` = farthest Manhattan distance from the crafting position. None if this is not an
    iron-goal episode or the pickaxe was never crafted. Raises KeyError if positions were not recorded."""
    if ep["goal"] != GOAL:
        return None
    steps = ep["steps"]
    i = craft_step([s["new_achievements"] for s in steps])
    if i is None:
        return None
    origin = tuple(steps[i]["pos"])
    visited, prev = {origin}, origin
    moves = revisits = far = 0
    for s in steps[i + 1:]:
        pos = tuple(s["pos"])
        if pos != prev:
            moves += 1
            revisits += pos in visited
            visited.add(pos)
        far = max(far, abs(pos[0] - origin[0]) + abs(pos[1] - origin[1]))
        prev = pos
    return {"after": len(steps) - 1 - i, "moves": moves, "revisits": revisits, "max_distance": far}


def nearest_iron_at_craft(ep: dict, protocol: dict) -> int | None:
    """Manhattan distance from the player to the nearest IRON cell of its floor at the step the stone
    pickaxe was crafted, read from the simulator's map in a replay of the recorded actions.
    Evaluator-only (the agent never sees this). None if never crafted or the floor holds no iron."""
    import numpy as np
    from craftax.craftax.constants import BlockType

    i = craft_step([s["new_achievements"] for s in ep["steps"]])
    if i is None:
        return None
    env = CraftaxAdapter(ep["goal"], ep["map_seed"], ep["env_seed"], max_steps=protocol["max_steps"],
                         end_on_goal=protocol["end_on_goal"])
    for s in ep["steps"][: i + 1]:
        res = env.step(s["action"])
    if "MAKE_STONE_PICKAXE" not in res.new_achievements:
        raise ReplayMismatch(f"{ep.get('episode_id')}: the replay does not craft the stone pickaxe at step {i}")
    r, c, floor = env.position()
    iron = np.argwhere(np.asarray(env.state.map[floor]) == BlockType.IRON.value)
    return int(np.abs(iron - np.array([r, c])).sum(1).min()) if len(iron) else None


def summarize_search(pairs: list[tuple[dict, int | None]]) -> dict:
    """``pairs``: (iron-goal episode, nearest iron at crafting). Split by whether iron was mined."""
    out = {}
    for key, want in (("reached", True), ("failed", False)):
        rows = [(search_after_craft(ep), d, ep) for ep, d in pairs if bool(ep["goal_reached"]) == want]
        rows = [(s, d, ep) for s, d, ep in rows if s is not None]
        moves = sum(s["moves"] for s, _, _ in rows)
        out[key] = {"n": len(rows), "nearest_iron_median": _median([d for _, d, _ in rows if d is not None]),
                    "max_distance_median": _median([s["max_distance"] for s, _, _ in rows]),
                    "revisit_share": sum(s["revisits"] for s, _, _ in rows) / moves if moves else None,
                    "after_median": _median([s["after"] for s, _, _ in rows]),
                    "died": sum(ep.get("terminated_by") == "env" for _, _, ep in rows)}
    return out


def render_search(sources: list[tuple[str, dict]]) -> str:
    L = ["# Search after crafting the stone pickaxe (iron goal)", "",
         "Episodes that crafted the pickaxe, split by whether iron was then mined. Nearest iron is read from the "
         "simulator's map at the crafting step (the agent does not see it). A revisit is a move onto a cell already "
         "occupied since crafting.", "",
         "| Run | Outcome | Episodes | Nearest iron, median cells | Farthest from crafting spot, median | Moves that revisit | Steps after crafting, median | Died |",
         "|---|---|---|---|---|---|---|---|"]
    for name, s in sources:
        for key, label in (("reached", "iron mined"), ("failed", "failed")):
            r = s[key]
            share = "-" if r["revisit_share"] is None else f"{100 * r['revisit_share']:.0f}%"
            L.append(f"| {name} | {label} | {r['n']} | {_n(r['nearest_iron_median'])} | {_n(r['max_distance_median'])} | "
                     f"{share} | {_n(r['after_median'])} | {r['died']} |")
    return "\n".join(L) + "\n"
