"""Iron-stall analysis: per-episode facts from ticks, verified replay of student episodes, tables."""
import copy

import pytest

from clat.data import EpisodeStore, ReplayMismatch, make_manifest, run_episode
from clat.env import ACTION_IDS, CENTER, N_COLS, N_ROWS, CraftaxAdapter
from clat.iron import (
    Tick, craft_step, episode_facts, render, summarize, summarize_reference, ticks_from_replay,
    ticks_from_store_episode,
)
from clat.teacher import StubTeacher

R0, C0 = CENTER


def grid(**cells):
    """9x11 lit grass; cells given as r4c3="IRON" (row 4, column 3)."""
    g = [["GRASS"] * N_COLS for _ in range(N_ROWS)]
    for k, name in cells.items():
        r, c = k[1:].split("c")
        g[int(r)][int(c)] = name
    return g


def tick(action="LEFT", changed=True, new=(), blocks=None, facing="west", pickaxe="none",
         health=9, food=9, drink=9, energy=9, hostile_near=False):
    return Tick(blocks=blocks or grid(), facing=facing, pickaxe=pickaxe, health=health, food=food, drink=drink,
                energy=energy, hostile_near=hostile_near, action=action, changed=changed, new=list(new))


PREFIX = [tick("DO", new=["COLLECT_WOOD"]), tick("PLACE_TABLE", new=["PLACE_TABLE"]),
          tick("MAKE_WOOD_PICKAXE", new=["MAKE_WOOD_PICKAXE"]), tick("DO", new=["COLLECT_STONE"], pickaxe="wood"),
          tick("MAKE_STONE_PICKAXE", new=["MAKE_STONE_PICKAXE"], pickaxe="wood")]


def test_facts_for_an_episode_that_crafts_then_stands_next_to_iron_without_mining():
    far = grid(**{f"r{R0}c{C0 - 3}": "IRON"})  # 3 west
    front = grid(**{f"r{R0}c{C0 - 1}": "IRON"})  # 1 west, in front when facing west
    ticks = PREFIX + [
        tick("LEFT", pickaxe="stone"),
        tick("LEFT", pickaxe="stone", blocks=far),
        tick("LEFT", pickaxe="stone", blocks=front, changed=False),
        tick("LEFT", pickaxe="stone", blocks=front, changed=False),
        tick("UP", pickaxe="stone", blocks=front, facing="west", food=0, health=1),
    ]
    f = episode_facts(ticks, goal_reached=False, ended="env")
    assert f["stage"] == 5 and f["t_craft"] == 4 and f["t_iron"] is None
    assert f["crafted"] and not f["mined"] and not f["saw_iron_before_craft"]
    a = f["after"]
    assert a["steps"] == 5 and a["no_effect"] == 2
    assert a["saw_iron"] and a["min_dist"] == 1 and a["next_to_iron"] and a["facing_iron"]
    assert a["do_facing_iron"] == 0
    assert a["longest_run"] == [4, "LEFT"]
    assert f["end"] == {"health": 1, "food": 0, "drink": 9, "energy": 9, "need_zero": True, "hostile_near": False}


def test_facts_for_a_miner_a_non_crafter_and_iron_seen_only_before_crafting():
    front = grid(**{f"r{R0}c{C0 - 1}": "IRON"})
    mined = PREFIX + [tick("LEFT", pickaxe="stone", blocks=front),
                      tick("DO", pickaxe="stone", blocks=front, new=["COLLECT_IRON"])]
    f = episode_facts(mined, goal_reached=True, ended="goal")
    assert f["stage"] == 6 and f["mined"] and f["t_iron"] == 6 and f["after"]["do_facing_iron"] == 1

    early = [tick("DO", blocks=front, changed=False)] + PREFIX[:3] + [tick("NOOP", hostile_near=True)]
    f = episode_facts(early, goal_reached=False, ended="env")
    assert f["stage"] == 3 and not f["crafted"] and f["after"] is None and f["t_craft"] is None
    assert f["end"]["hostile_near"] and not f["end"]["need_zero"]

    seen_before = [tick("LEFT", blocks=front)] + PREFIX + [tick("LEFT", pickaxe="stone")]
    f = episode_facts(seen_before, goal_reached=False, ended="env")
    assert f["saw_iron_before_craft"] and not f["after"]["saw_iron"] and f["after"]["min_dist"] is None


def test_unlit_cells_are_not_iron_seen():
    dark = grid()
    dark[R0][C0 - 2] = None
    f = episode_facts(PREFIX + [tick("LEFT", pickaxe="stone", blocks=dark)], goal_reached=False, ended="env")
    assert not f["after"]["saw_iron"]


def _record(goal, actions, max_steps):
    """An evaluation-format episode record made by playing fixed actions (as clat.runner writes it)."""
    row = make_manifest("synthetic", 1, goals=[goal])[0]
    env = CraftaxAdapter(goal, row["map_seed"], row["env_seed"], max_steps=max_steps)
    steps = []
    for a in actions:
        if env.done:
            break
        res = env.step(ACTION_IDS[a])
        steps.append({"action": ACTION_IDS[a], "new_achievements": res.new_achievements,
                      "state_changed": res.state_changed, "terminated": res.terminated, "truncated": res.truncated})
    return {"episode_id": row["episode_id"], "goal": goal, "map_seed": row["map_seed"], "env_seed": row["env_seed"],
            "n_steps": len(steps), "achievements": env.unlocked_achievements(), "goal_reached": env.goal_reached,
            "terminated_by": None, "steps": steps}


def test_replay_reproduces_a_student_episode_and_refuses_a_record_that_does_not_match():
    acts = ["LEFT", "DO", "UP", "DO", "RIGHT", "DO", "DOWN", "DO", "LEFT", "LEFT", "DO", "NOOP"]
    proto = {"max_steps": len(acts), "end_on_goal": True}
    rec = _record("collect_iron", acts, len(acts))
    ticks = ticks_from_replay(rec, proto)
    assert [t.action for t in ticks] == acts
    assert [t.changed for t in ticks] == [s["state_changed"] for s in rec["steps"]]
    assert len(ticks[0].blocks) == N_ROWS and len(ticks[0].blocks[0]) == N_COLS

    bad = copy.deepcopy(rec)
    bad["steps"][3]["state_changed"] = not bad["steps"][3]["state_changed"]
    with pytest.raises(ReplayMismatch):
        ticks_from_replay(bad, proto)
    bad = copy.deepcopy(rec)
    bad["achievements"] = rec["achievements"] + ["COLLECT_IRON"]
    with pytest.raises(ReplayMismatch):
        ticks_from_replay(bad, proto)
    bad = copy.deepcopy(rec)
    bad["steps"].append(dict(bad["steps"][-1]))  # one step more than the episode can have
    bad["n_steps"] += 1
    with pytest.raises(ReplayMismatch):
        ticks_from_replay(bad, proto)
    bad = copy.deepcopy(rec)
    bad["steps"] = bad["steps"][:-2]  # the record stops while the episode is still running
    bad["n_steps"] -= 2
    with pytest.raises(ReplayMismatch):
        ticks_from_replay(bad, proto)


def test_ticks_from_a_teacher_store_episode(tmp_path):
    store = EpisodeStore(tmp_path)
    row = make_manifest("synthetic", 1, goals=["collect_iron"])[0]
    agent = StubTeacher()
    proto = {"max_steps": 15, "end_on_goal": True, "history_len": 0,
             "prompt_version": "balrog-style-craftax-adaptation-v1"}
    run_episode(store, row, agent, proto, {"id": agent.teacher_id})
    ep = store.load_episode(row["episode_id"])
    ticks = ticks_from_store_episode(ep)
    assert len(ticks) == len(ep["steps"]) == 15
    assert [t.changed for t in ticks] == [s["state_changed"] for s in ep["steps"]]
    assert [ACTION_IDS[t.action] for t in ticks] == [s["executed_action"] for s in ep["steps"]]


def test_craft_step():
    assert craft_step([[], ["COLLECT_WOOD"], ["MAKE_STONE_PICKAXE", "X"], []]) == 2
    assert craft_step([[], []]) is None


def test_summary_and_tables():
    far = grid(**{f"r{R0}c{C0 - 3}": "IRON"})
    front = grid(**{f"r{R0}c{C0 - 1}": "IRON"})
    never_saw = episode_facts(PREFIX + [tick("LEFT", pickaxe="stone", changed=False, food=0)] * 1, False, "env")
    saw_far = episode_facts(PREFIX + [tick("LEFT", pickaxe="stone", blocks=far), tick("UP", pickaxe="stone")], False, "env")
    stood = episode_facts(PREFIX + [tick("LEFT", pickaxe="stone", blocks=front)], False, "env")
    mined = episode_facts(PREFIX + [tick("DO", pickaxe="stone", blocks=front, new=["COLLECT_IRON"])], True, "goal")
    no_craft = episode_facts(PREFIX[:3], False, "env")
    s = summarize([never_saw, saw_far, stood, mined, no_craft])
    assert s["n"] == 5 and s["crafted"] == 4 and s["mined"] == 1
    assert s["reached"] == {"wood_pickaxe": 5, "stone": 4, "stone_pickaxe": 4, "iron": 1}
    t = s["tail"]
    assert t["n"] == 3 and t["never_saw_iron"] == 1 and t["saw_not_next"] == 1 and t["next_not_mined"] == 1
    assert t["need_zero"] == 1 and t["steps_median"] == 1 and t["no_effect_steps"] == 1 and t["steps_total"] == 4

    ref = summarize_reference([{"t_craft": 40, "n_steps": 41}, {"t_craft": None, "n_steps": 200}])
    assert ref == {"n": 2, "crafted": 1, "t_craft_median": 40}

    text = render([{"name": "teacher", "iron": s, "reference": ref, "excluded": []},
                   {"name": "empty", "iron": summarize([]), "reference": summarize_reference([]),
                    "excluded": ["ep-1: replay differs"]}])
    assert "| teacher | 5 | 5 | 4 | 4 | 1 |" in text
    assert "| teacher | 3 | 1 | 1 | 1 |" in text
    assert "| teacher | 4/5 | 1/2 |" in text
    assert "| empty | 0 |" in text and "ep-1: replay differs" in text
    assert "final maps" in text


# --------------------------------------------------------------------------- search after crafting (recorded positions)

def _st(pos, new=()):
    return {"pos": list(pos), "new_achievements": list(new)}


def test_search_statistics_from_recorded_positions():
    from clat.iron import search_after_craft, summarize_search
    steps = [_st((5, 5, 0)), _st((5, 5, 0), ["MAKE_STONE_PICKAXE"]), _st((5, 6, 0)), _st((5, 5, 0)), _st((5, 6, 0)), _st((5, 8, 0))]
    ep = {"goal": "collect_iron", "goal_reached": False, "terminated_by": "env", "steps": steps}
    assert search_after_craft(ep) == {"after": 4, "moves": 4, "revisits": 2, "max_distance": 3}
    assert search_after_craft({**ep, "steps": steps[:1]}) is None            # never crafted
    assert search_after_craft({**ep, "goal": "collect_stone"}) is None
    with pytest.raises(KeyError):
        search_after_craft({**ep, "steps": [{"new_achievements": ["MAKE_STONE_PICKAXE"]}, {"new_achievements": []}]})
    ok = {**ep, "goal_reached": True, "terminated_by": "goal"}
    s = summarize_search([(ep, 18), (ep, 20), (ok, 7), ({**ep, "steps": steps[:1]}, None)])
    assert s["failed"] == {"n": 2, "nearest_iron_median": 19, "max_distance_median": 3, "revisit_share": 0.5,
                           "after_median": 4, "died": 2}
    assert s["reached"]["n"] == 1 and s["reached"]["nearest_iron_median"] == 7 and s["reached"]["died"] == 0


def test_nearest_iron_is_measured_on_the_simulator_map_at_the_crafting_step():
    from clat.iron import nearest_iron_at_craft
    # an episode that never crafts: nothing to measure, and the replay itself must work
    ep = {"goal": "collect_iron", "map_seed": 90000001, "env_seed": 90500001,
          "steps": [{"action": 0, "new_achievements": []}] * 3}
    assert nearest_iron_at_craft(ep, {"max_steps": 3, "end_on_goal": True}) is None
