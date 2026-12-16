import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("iron_funnel", ROOT / "scripts/iron_funnel.py")
iron_funnel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(iron_funnel)


def test_paired_steps_use_only_shared_successes():
    def run(*rows):
        return {key: {"mined": mined, "n_steps": steps} for key, mined, steps in rows}

    before = run(("a", True, 50), ("b", False, 10), ("c", True, 12), ("d", True, 140))
    after = run(("a", True, 40), ("b", True, 180), ("c", False, 200), ("d", True, 120))
    expected = {"gained": 1, "lost": 1, "both_mined": 2, "median_step_delta": -15}
    assert iron_funnel.paired_mining(before, after) == expected


def test_iron_only_control_requires_the_same_checkpoint(tmp_path, monkeypatch):
    row = {"episode_id": "iron", "map_seed": 1, "env_seed": 2, "gen_seed": 3, "goal": "collect_iron"}
    summary = dict.fromkeys(iron_funnel.PROTOCOL_KEYS)
    summary.update(arch="hnet", goal_filter="collect_iron", ckpt="/hnet/best.pt",
                   slot={"rule": "control"}, n_episodes=1)
    monkeypatch.setattr(iron_funnel, "load_json", lambda _: summary)
    monkeypatch.setattr(iron_funnel, "read_jsonl", lambda _: [row])
    expected = {iron_funnel.signature(row)}
    assert iron_funnel.load_arm(tmp_path, "control", expected, summary)[1] == [row]
    with pytest.raises(ValueError, match="checkpoint"):
        iron_funnel.load_arm(tmp_path, "control", expected, {**summary, "ckpt": "/hnet/last.pt"})
