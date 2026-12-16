import json
from pathlib import Path
from types import SimpleNamespace

import torch

from clat.env import ACTION_IDS
from clat.iron import episode_facts, funnel_summary
from clat.rules import Rule, make_rule
from clat.slot import choose
from test_explore import GRASS, IRON_IN_STONE, IRON_NORTH, grid
from test_iron import tick


ROOT = Path(__file__).resolve().parents[1]
SCORES = torch.zeros(len(ACTION_IDS))
GOAL = "collect_iron"


def test_iron_subgoal_only_changes_the_prompt_until_the_pickaxe_exists():
    rule = make_rule({"rule": "iron_subgoal"})
    assert Rule().prompt_goal(None, None, GOAL) == GOAL
    assert rule.prompt_goal(None, grid(GRASS, pickaxe="wood"), GOAL) == "make_stone_pickaxe"
    assert rule.prompt_goal(None, grid(GRASS, pickaxe="stone"), GOAL) == GOAL
    assert rule.prompt_goal(None, grid(GRASS), "collect_stone") == "collect_stone"
    tau, bias = rule.decide(None, None, GOAL, SCORES, None)
    assert tau == 1 and not bias.any()


def test_iron_search_recalls_an_earlier_sighting_and_only_steers_after_craft():
    rule = make_rule({"rule": "iron_subgoal_search"})
    state = rule.start({}, None)
    rule.observe(state, grid(IRON_NORTH, pickaxe="wood"), (20, 25, 0))
    wood = grid(GRASS, pickaxe="wood")
    rule.observe(state, wood, (26, 25, 0))
    assert not rule.decide(state, wood, GOAL, SCORES, None)[1].any()

    stone = grid(GRASS, pickaxe="stone")
    rule.observe(state, stone, (26, 25, 0))
    tau, bias = rule.decide(state, stone, GOAL, SCORES, None)
    assert tau == 1 and torch.isfinite(bias).nonzero().flatten().tolist() == [ACTION_IDS["UP"]]
    adjacent = grid(GRASS, pickaxe="stone")
    adjacent.blocks[3][5] = "IRON"
    rule.observe(state, adjacent, (17, 25, 0))
    assert not rule.decide(state, adjacent, GOAL, SCORES, None)[1].any()


def test_iron_search_uses_a_frontier_when_known_ore_has_no_walkable_approach():
    rule = make_rule({"rule": "iron_subgoal_search"})
    state = rule.start({}, None)
    stone = grid(IRON_IN_STONE, pickaxe="stone")
    rule.observe(state, stone, (20, 20, 0))
    _, bias = rule.decide(state, stone, GOAL, SCORES, None)
    assert torch.isfinite(bias).sum() == 1


def test_iron_facts_time_sight_only_after_crafting():
    a = tick(new=["MAKE_STONE_PICKAXE"])
    b = tick(pickaxe="stone")
    c = tick(pickaxe="stone", action="DO", new=["COLLECT_IRON"])
    a.blocks[3][5] = "IRON"
    c.blocks[3][5] = "IRON"
    facts = episode_facts([a, b, c], True, "goal")
    assert facts["t_craft"] == 0 and facts["saw_iron_before_craft"]
    assert facts["after"]["first_iron_tick"] == 2 and facts["t_iron"] == 2
    counts = funnel_summary([facts])
    assert (counts["crafted"], counts["seen_after_craft"], counts["mined"]) == (1, 1, 1)
    assert (counts["median_steps_to_craft"], counts["median_steps_craft_to_sight"],
            counts["median_steps_sight_to_mine"]) == (1, 1, 1)


def test_full_iron_followup_uses_sixty_maps_from_the_original_dev_manifest():
    manifest = json.loads((ROOT / "manifests/dev_large.json").read_text())
    from clat.iron import iron_dev_rows
    rows = iron_dev_rows(manifest)
    assert rows == [r for r in manifest if r["goal"] == GOAL]
    assert len(rows) == len({r["map_seed"] for r in rows}) == 60


def test_masked_movement_cannot_sample_a_zero_probability_action(monkeypatch):
    bias = torch.full_like(SCORES, -torch.inf)
    idx = ACTION_IDS["RIGHT"]
    bias[idx] = 0
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: torch.zeros(1, dtype=torch.float64))
    chosen, _ = choose(SCORES, 1.0, bias, torch.Generator())
    assert chosen == idx


def test_runner_switches_the_prompt_and_preserves_iron_as_the_termination_goal(monkeypatch):
    from clat import runner
    used_prompts = []

    class TwoDecisions:
        def __init__(self, goal, *args, **kwargs):
            assert goal == GOAL and kwargs["end_on_goal"]
            self.obs = grid(GRASS, pickaxe="wood")
            self.done = self.goal_reached = False

        def position(self):
            return (20, 20, 0)

        def step(self, action):
            self.goal_reached = self.done = self.obs.pickaxe == "stone"
            self.obs = grid(GRASS, pickaxe="stone")
            achievement = "COLLECT_IRON" if self.done else "MAKE_STONE_PICKAXE"
            return SimpleNamespace(goal_reached=self.goal_reached, reward_env=1.0, terminated=self.done,
                                   truncated=False, new_achievements=[achievement], state_changed=True,
                                   terminated_by="goal" if self.done else None)

        def unlocked_achievements(self):
            return ["MAKE_STONE_PICKAXE", "COLLECT_IRON"]

    def generate(_policy, _tok, prompts, *args, **kwargs):
        used_prompts.extend(prompts)
        response = "<reasoning>do it</reasoning>\n<action>DO</action>"
        return [SimpleNamespace(prompt_ids=[1], response_ids=[2], response_bytes=response.encode(),
                                value=None, logp_sum=0.0, stop_reason="stop_seq",
                                n_chunks_prompt=None, n_chunks_total=None, text=response,
                                slot={"status": "scored", "chosen": ACTION_IDS["DO"],
                                      "model_top": ACTION_IDS["DO"], "tau": 1.0}) for p in prompts]

    monkeypatch.setattr(runner, "CraftaxAdapter", TwoDecisions)
    monkeypatch.setattr(runner, "decode_observation", lambda view: view)
    monkeypatch.setattr(runner, "student_prompt", lambda view, goal: goal)
    monkeypatch.setattr(runner, "generate_batch_slot", generate)
    row = {"episode_id": "test", "goal": GOAL, "map_seed": 1, "env_seed": 2, "gen_seed": 3}
    [episode] = runner.run_policy_episodes(None, None, [row], {"max_steps": 6, "end_on_goal": True},
                                           {}, rule=make_rule({"rule": "iron_subgoal"}))
    assert episode["goal"] == GOAL and episode["goal_reached"]
    assert [s["prompt_goal"] for s in episode["steps"]] == ["make_stone_pickaxe", GOAL]
    assert used_prompts == ["Make a stone pickaxe.", "Collect iron."]
