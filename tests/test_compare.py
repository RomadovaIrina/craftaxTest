"""Paired comparison of two evaluations on the same maps, and the larger development manifest."""
import pytest

from clat.compare import paired, render
from clat.data import check_manifests, load_json
from clat.env import GOALS


def ep(i, goal, ok, n, by="env"):
    return {"episode_id": f"{goal}-{i}", "goal": goal, "goal_reached": ok, "n_steps": n,
            "terminated_by": "goal" if ok else (None if by == "limit" else by), "truncated": by == "limit" and not ok}


def test_paired_counts_steps_and_failures():
    base = [ep(0, "collect_iron", True, 100), ep(1, "collect_iron", False, 60), ep(2, "collect_iron", False, 500, "limit"),
            ep(3, "collect_iron", True, 80)]
    var = [ep(0, "collect_iron", True, 70), ep(1, "collect_iron", True, 90), ep(2, "collect_iron", False, 200),
           ep(3, "collect_iron", False, 40)]
    d = paired(base, var)
    g = d["collect_iron"]
    assert (g["n"], g["base_sr"], g["variant_sr"], g["gained"], g["lost"]) == (4, 0.5, 0.5, 1, 1) and g["sign_p"] == 1.0
    assert g["both_solved"] == 1 and (g["steps_base_median"], g["steps_variant_median"], g["steps_diff_median"]) == (100, 70, -30)
    assert (g["base"]["fail_n"], g["base"]["fail_death"], g["base"]["fail_limit"], g["base"]["fail_len_median"]) == (2, 1, 1, 280)
    assert (g["variant"]["fail_n"], g["variant"]["fail_death"], g["variant"]["fail_len_median"]) == (2, 2, 120)
    assert d["all"]["n"] == 4 and list(d) == ["collect_iron", "all"]
    text = render("control", "frontier", d)
    assert "collect_iron" in text and "+1 / -1" in text and "-30" in text and "280" in text


def test_sign_test_and_empty_cells():
    base = [ep(i, "collect_stone", False, 50) for i in range(6)]
    var = [ep(i, "collect_stone", True, 30) for i in range(6)]
    g = paired(base, var)["collect_stone"]
    assert (g["gained"], g["lost"]) == (6, 0) and g["sign_p"] == pytest.approx(2 / 64)
    assert g["both_solved"] == 0 and g["steps_diff_median"] is None and g["variant"]["fail_len_median"] is None
    assert "-" in render("a", "b", paired(base, var))


def test_different_episode_sets_are_refused():
    with pytest.raises(ValueError):
        paired([ep(0, "collect_iron", True, 1)], [ep(1, "collect_iron", True, 1)])
    with pytest.raises(ValueError):
        paired([ep(0, "collect_iron", True, 1)], [ep(0, "collect_iron", True, 1), ep(1, "collect_iron", True, 1)])


def test_dev_large_is_disjoint_and_balanced():
    dev, big = load_json("manifests/dev.json"), load_json("manifests/dev_large.json")
    assert len(big) == 300 and all(sum(r["goal"] == g for r in big) == 60 for g in GOALS)
    assert not {r["map_seed"] for r in dev} & {r["map_seed"] for r in big}
    assert all(r["split"] == "dev" and r["episode_id"].startswith("devL-") for r in big)
    check_manifests(load_json("manifests/dataset.json"), load_json("manifests/final_eval.json"), dev, big)
    cfg = load_json("configs/eval_dev_large.json")
    small = load_json("configs/eval_dev.json")
    assert cfg["manifest"] == "manifests/dev_large.json"
    assert {k: v for k, v in cfg.items() if k not in ("manifest", "_note")} == {k: v for k, v in small.items() if k not in ("manifest", "_note")}
