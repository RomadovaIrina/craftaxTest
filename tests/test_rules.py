"""Rules for the action point, and what the runner records about them."""
import json
from pathlib import Path

import pytest
import torch

from clat.data import make_manifest
from clat.env import ACTION_NAMES, CraftaxAdapter
from clat.evaluate import summarize_episodes
from clat.models import ActorCritic, GPT2, GPT2Config
from clat.rules import FixedTemperature, Rule, make_rule
from clat.runner import run_policy_episodes
from clat.tokenization import ByteTokenizer

ROOT = Path(__file__).resolve().parents[1]
Z = torch.zeros(43)
PROTO, GEN = {"max_steps": 3, "end_on_goal": True}, {"max_response_bytes": 48, "temperature": 1.0}


@pytest.fixture(scope="module")
def tiny_policy():
    tok = ByteTokenizer()
    torch.manual_seed(0)
    lm = GPT2(GPT2Config(vocab_size=tok.vocab_size, n_layer=2, d_model=64, n_head=4, d_ff=128, n_ctx=2048))
    return ActorCritic(lm, value_init_seed=0), tok


def test_control_and_fixed_temperature_decisions():
    tau, bias = Rule().decide(None, None, "collect_iron", Z, None)
    assert tau == 1.0 and torch.equal(bias, Z)
    tau, bias = FixedTemperature(0.5).decide(None, None, "collect_iron", Z, None)
    assert tau == 0.5 and torch.equal(bias, Z)
    assert make_rule(None) is None and make_rule({"rule": "control"}).name == "control"
    assert make_rule({"rule": "temperature", "tau": 2.0}).tau == 2.0
    assert make_rule({"rule": "temperature", "tau": 2.0}).describe() == {"rule": "temperature", "tau": 2.0}
    with pytest.raises(ValueError):
        make_rule({"rule": "nonsense"})
    with pytest.raises(ValueError):
        make_rule({"rule": "temperature", "tau": 0})


def test_position_is_row_column_floor_and_moves_as_the_actions_say():
    env = CraftaxAdapter("place_table", 90000001, 90500001, max_steps=20)
    r, c, f = env.position()
    assert f == 0 and 0 <= r < 64 and 0 <= c < 64
    seen = {}
    for name, (dr, dc) in (("UP", (-1, 0)), ("DOWN", (1, 0)), ("LEFT", (0, -1)), ("RIGHT", (0, 1))):
        for _ in range(2):  # the first press may only turn the player
            before = env.position()
            env.step(ACTION_NAMES.index(name))
            after = env.position()
            if after != before:
                seen[name] = (after[0] - before[0], after[1] - before[1]) == (dr, dc)
    assert seen and all(seen.values()), seen


def test_runner_records_what_the_rule_did(tiny_policy):
    pol, tok = tiny_policy
    rows = make_manifest("synthetic", 1, goals=["place_table"], rng_seed=5)
    eps = run_policy_episodes(pol, tok, rows, PROTO, GEN, rule=Rule(), keep_slot=False)
    s = eps[0]["steps"][0]
    assert {"pos", "slot_status", "slot_chosen", "slot_model_top", "slot_override", "slot_tau"} <= set(s)
    assert len(s["pos"]) == 3 and "slot_l" not in s
    plain = run_policy_episodes(pol, tok, rows, PROTO, GEN)
    assert "slot_status" not in plain[0]["steps"][0] and len(plain[0]["steps"][0]["pos"]) == 3
    with pytest.raises(ValueError):
        run_policy_episodes(pol, tok, rows, PROTO, GEN, rule=Rule(), greedy=True)


class Probe(Rule):
    name = "probe"

    def start(self, row, env):
        return {"row": row["episode_id"], "seen": []}

    def observe(self, state, view, pos):
        state["seen"].append((pos, view.facing))


def test_rule_state_is_per_episode_and_sees_every_observation(tiny_policy):
    pol, tok = tiny_policy
    rows = make_manifest("synthetic", 2, goals=["place_table"], rng_seed=5)
    probe = Probe()
    states = []
    start = probe.start
    probe.start = lambda row, env: states.append(start(row, env)) or states[-1]
    run_policy_episodes(pol, tok, rows, PROTO, GEN, rule=probe)
    assert [s["row"] for s in states] == [r["episode_id"] for r in rows]
    assert all(len(s["seen"]) == 3 and len(s["seen"][0][0]) == 3 for s in states)


def test_plain_generation_is_unchanged_by_the_follow_up_code(tiny_policy):
    # The golden file was written by the code as it was before the follow-up work, on this machine (CPU, torch 2.15).
    # On another platform or torch build the sampled text may differ for numerical reasons alone.
    pol, tok = tiny_policy
    golden = json.loads((ROOT / "tests/data/plain_generation_golden.json").read_text(encoding="utf-8"))
    eps = run_policy_episodes(pol, tok, make_manifest("synthetic", 2, goals=["place_table"], rng_seed=5), PROTO, GEN)
    assert [[[s["text"], s["action"]] for s in e["steps"]] for e in eps] == golden


def test_summary_reports_how_often_the_rule_changed_the_action():
    def ep(steps):
        base = {"prompt_tokens": 1, "prompt_bytes": 1, "response_tokens": 1, "response_bytes": 1, "parse_status": "ok",
                "fallback": False, "latency_s": 0.0, "chunks_prompt": None, "chunks_total": None, "reward_env": 0.0,
                "state_changed": True, "stop_reason": "stop_seq"}
        return {"goal": "place_table", "goal_reached": False, "n_steps": len(steps), "return_env": 0.0, "return_total": 0.0,
                "achievements": [], "n_invalid": 0, "wall_s": 0.0, "terminated": True, "truncated": False, "terminated_by": "env",
                "steps": [{**base, **s} for s in steps]}
    s = summarize_episodes([ep([{"slot_status": "scored", "slot_override": True},
                                {"slot_status": "scored", "slot_override": False},
                                {"slot_status": "not_reached", "slot_override": None},
                                {"slot_status": "scored", "slot_override": False}])])
    assert s["slot_scored_rate"] == 0.75 and s["slot_override_rate"] == pytest.approx(1 / 3)
    assert "slot_scored_rate" not in summarize_episodes([ep([{}])])


# --------------------------------------------------------------------------- state-dependent temperature

def test_temperature_is_low_when_the_target_is_in_view_and_high_while_searching():
    from test_explore import GRASS, IRON_NORTH, grid
    from clat.rules import StateTemperature
    r = make_rule({"rule": "state_temperature", "low": 0.5, "high": 1.5})
    assert isinstance(r, StateTemperature) and r.describe() == {"rule": "state_temperature", "low": 0.5, "high": 1.5}
    s = r.start({}, None)

    def tau(view, goal):
        r.observe(s, view, (20, 20, 0))
        t, bias = r.decide(s, view, goal, Z, None)
        assert torch.equal(bias, Z)
        return t

    assert tau(grid(IRON_NORTH, pickaxe="stone"), "collect_iron") == 0.5     # iron in view
    assert tau(grid(GRASS, pickaxe="stone"), "collect_iron") == 1.5          # searching
    assert tau(grid(GRASS, wood=3), "place_table") == 0.5                    # nothing to search for
    with pytest.raises(ValueError):
        make_rule({"rule": "state_temperature", "low": 0.0, "high": 1.0})


# --------------------------------------------------------------------------- survival reflexes

def test_survival_rule_serves_the_lowest_need_and_then_lets_go():
    from test_explore import GRASS, grid
    from clat.env import Entity
    from clat.rules import SurvivalRule
    r = make_rule({"rule": "survival", "beta": 8, "sleep": True})
    assert isinstance(r, SurvivalRule) and r.describe() == {"rule": "survival", "beta": 8.0, "frontier_beta": 0.0,
                                                           "weighted": False, "low": 3, "high": 7, "sleep": True}
    s = r.start({}, None)

    def act(view):
        r.observe(s, view, (20, 20, 0))
        tau, bias = r.decide(s, view, "collect_iron", Z, None)
        assert tau == 1.0 and sorted(bias.tolist())[-2] == 0.0          # at most one action is pushed
        return ACTION_NAMES[int(bias.argmax())] if float(bias.max()) > 0 else None

    def view(rows=GRASS, facing="north", **levels):
        v = grid(rows)
        v.facing = facing
        for k, x in levels.items():
            setattr(v, k, x)
        return v

    water_west = GRASS[:4] + ["....~......"] + GRASS[5:]                 # water one cell west of the player
    water_far = GRASS[:4] + ["~.........."] + GRASS[5:]
    assert act(view(water_west)) is None                                 # nothing is low: the model acts alone
    assert act(view(water_far, drink=3)) == "LEFT"                       # thirsty: walk to the water
    assert act(view(water_west, drink=3, facing="north")) == "LEFT"      # next to it: turn to face it
    assert act(view(water_west, drink=4, facing="west")) == "DO"         # facing it: drink, and keep drinking
    assert act(view(water_west, drink=6, facing="west")) == "DO"
    assert act(view(water_west, drink=7, facing="west")) is None         # back at the upper level: let go
    cow = view(food=2)
    cow.creatures = [Entity("creature", "cow", 4, 8, cls=1)]             # three cells east
    assert act(cow) == "RIGHT"
    cow.creatures = [Entity("creature", "cow", 3, 5, cls=1)]             # directly north, already facing it
    assert act(cow) == "DO"
    assert act(view(energy=2)) == "SLEEP"
    asleep = view(energy=4)
    asleep.sleeping = True
    assert act(asleep) is None                                           # asleep: nothing to press until rested
    r2 = make_rule({"rule": "survival", "beta": 8, "sleep": False})
    s2 = r2.start({}, None)
    r2.observe(s2, view(energy=0), (20, 20, 0))
    assert float(r2.decide(s2, view(energy=0), "collect_iron", Z, None)[1].abs().sum()) == 0.0
    both = view(water_west, drink=2, food=1, facing="west")              # two needs low: the lower one first
    both.creatures = [Entity("creature", "cow", 3, 5, cls=1)]
    s3 = r.start({}, None)
    r.observe(s3, both, (20, 20, 0))
    assert ACTION_NAMES[int(r.decide(s3, both, "collect_iron", Z, None)[1].argmax())] == "UP"   # turn to the cow
