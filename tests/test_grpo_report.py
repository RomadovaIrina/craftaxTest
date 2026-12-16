import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import grpo_report_data as d


def _rows(successes):
    return {i: {"key": ("collect_iron", i, 50+i, 90+i), "goal": "collect_iron",
                "won": i in successes, "steps": 10+i} for i in range(5)}


def test_paired_results_use_identical_seeds_and_do_not_mix_failures_with_steps():
    a, b = _rows([0, 3]), _rows([1, 2, 3])
    assert d.paired(a, b) == ([1, 2], [0], [3])
    assert d.paired(a, b, "place_table") == ([], [], [])
    b[1]["key"] = ("collect_iron", 1, 51, 101)
    with pytest.raises(ValueError, match="Unpaired"):
        d.paired(a, b)


def test_replay_is_tied_to_exact_actions_and_protocol():
    row = _rows([0])[0]
    row.update(id="ep", actions=[4, 3])
    arms = {split: {label: {"ep": dict(row)} for label in d.PRIMARY} for split in d.SPLITS}
    cache = {f"{label}/ep": dict(digest=d.trajectory_key(row), goal_reached=True,
                                 STONE=2, IRON=4, after={"next_to_iron":True}) for label in d.PRIMARY}
    d.add_replay(arms, cache)
    assert d.reached(arms["final"]["sft"], "collect_iron", "adjacent") == 1
    arms["confirm"]["slow_s0"]["ep"]["actions"] = [4, 2]
    with pytest.raises(ValueError, match="refresh"):
        d.add_replay(arms, cache)


def test_event_times_use_one_based_steps_and_include_terminal_action():
    ep = dict(episode_id="a", goal="place_table", map_seed=4, env_seed=5, gen_seed=6,
              n_steps=2, goal_reached=True, terminated_by="goal",
              steps=[dict(action=1, state_changed=False, new_achievements=[]),
                     dict(action=4, state_changed=True, new_achievements=["PLACE_TABLE"])])
    r = d.compact(ep)
    assert r["unlock"]["PLACE_TABLE"] == 2 and r["no_effect"] == 1
    ep["goal_reached"] = False
    with pytest.raises(ValueError):
        d.compact(ep)
