"""Report and paired statistics: missing artifacts are shown as not run, never filled in."""
import json

from clat.metrics import paired_comparison
from clat.report import build


def test_paired_comparison_counts_and_mcnemar():
    a = {f"e{i}": i < 3 for i in range(10)}          # 3 successes before
    b = {f"e{i}": i < 6 for i in range(10)}          # the same 3 plus 3 new ones
    c = paired_comparison(a, b, n_boot=2000)
    assert (c["n"], c["b_only"], c["a_only"]) == (10, 3, 0)
    assert abs(c["diff"] - 0.3) < 1e-12 and c["ci_low"] <= 0.3 <= c["ci_high"]
    assert abs(c["mcnemar_p"] - 0.25) < 1e-12        # exact two-sided: 2 * 0.5**3
    same = paired_comparison(a, a, n_boot=200)
    assert same["diff"] == 0 and same["mcnemar_p"] == 1.0
    assert paired_comparison(a, {"other": True}) == {"n": 0}


def test_report_marks_missing_stages_as_not_run(tmp_path):
    out = tmp_path / "r.html"
    build({"pretrain": {"gpt2": str(tmp_path / "none")}, "ppo": {"r1": str(tmp_path / "none")},
           "zeroshot_stats": str(tmp_path / "none.json")}, out)
    html = out.read_text(encoding="utf-8")
    assert html.count("Not run:") >= 7
    assert "%" not in html.split("<body>")[1]        # no number appears without an artifact


def test_report_flags_synthetic_stats(tmp_path):
    row = {"achievement": "PLACE_TABLE", "episodes": 1, "n": 2, "sr": 0.5, "ci_low": 0.1, "ci_high": 0.9}
    stats = {"synthetic": True, "teacher_ids": ["stub"], "prompt_versions": ["v"], "n_episodes_complete": 2, "n_incomplete": 0,
             "n_steps": 5, "achievement_sr": [row], "goal_sr": [{**row, "goal": "place_table"}],
             "goal_distribution": {"place_table": 2}, "episode_len": {"mean": 2.5, "median": 2.5, "min": 2, "max": 3},
             "ended": {"goal": 1, "env": 0, "truncated": 1}, "both_tags_rate": 1.0, "valid_format_rate": 1.0,
             "ineffective_valid_rate": 0.0, "parse_status": {"ok": 5},
             "usage": {"prompt_tokens_per_step": 0, "completion_tokens_per_step": 0},
             "supervised_filter": {"kept": 5, "removed": {}}}
    p = tmp_path / "s.json"
    p.write_text(json.dumps(stats))
    out = tmp_path / "r.html"
    build({"dataset_stats": str(p)}, out)
    html = out.read_text(encoding="utf-8")
    assert "Synthetic / smoke artifact" in html and "50.0% (1/2)" in html


def _eval_dir(tmp_path, name, reached, prefix="e"):
    d = tmp_path / name; d.mkdir()
    eps = [{"episode_id": f"{prefix}{i}", "goal": "place_table", "goal_reached": r, "achievements": [], "return_env": 0.0,
            "n_steps": 1, "terminated_by": "env", "truncated": False,
            "steps": [{"parse_status": "ok", "fallback": False, "state_changed": True, "stop_reason": "eos", "text": "x",
                       "prompt_tokens": 1, "response_tokens": 1, "prompt_bytes": 1, "response_bytes": 1, "latency_s": 0.1}]}
           for i, r in enumerate(reached)]
    (d / "episodes.jsonl").write_text("\n".join(json.dumps(e) for e in eps))
    from clat.evaluate import summarize_episodes
    (d / "summary.json").write_text(json.dumps({**summarize_episodes(eps), "arch": name, "params": {"total": 1},
                                                "greedy": False, "peak_vram_mb": None}))
    return str(d)


def test_report_compares_models_on_shared_episodes(tmp_path):
    g = _eval_dir(tmp_path, "gpt2", [True, False, False, False])
    h = _eval_dir(tmp_path, "hybrid", [True, True, True, False])
    out = tmp_path / "r.html"
    build({"eval_pre": {"gpt2": g, "hybrid": h}, "cross_pairs": [["gpt2", "hybrid", "eval_pre"]]}, out)
    html = out.read_text(encoding="utf-8")
    assert "Hybrid vs GPT-2 on the same held-out episodes" in html and "+50.0 pp" in html and "2 / 0" in html
    build({"eval_pre": {"gpt2": g}, "cross_pairs": [["gpt2", "hybrid", "eval_pre"]]}, out)   # one side missing
    assert "Hybrid vs GPT-2 on the same held-out episodes" not in out.read_text(encoding="utf-8")


def test_report_shows_disjoint_episode_sets_instead_of_crashing(tmp_path):
    g = _eval_dir(tmp_path, "gpt2", [True, False], prefix="a")
    h = _eval_dir(tmp_path, "hybrid", [True, True], prefix="b")
    out = tmp_path / "r.html"
    build({"eval_pre": {"gpt2": g, "hybrid": h}, "eval_post": {"r1": h}, "pairs": {"r1": "gpt2"},
           "cross_pairs": [["gpt2", "hybrid", "eval_pre"]]}, out)
    html = out.read_text(encoding="utf-8")
    assert html.count("no shared episodes") == 2


def test_report_pairs_only_the_shared_episodes(tmp_path):
    g = _eval_dir(tmp_path, "gpt2", [True, False, False, False])
    h = _eval_dir(tmp_path, "hybrid", [True, True, True, False, True, True])
    out = tmp_path / "r.html"
    build({"eval_pre": {"gpt2": g, "hybrid": h}, "cross_pairs": [["gpt2", "hybrid", "eval_pre"]]}, out)
    assert "<td>4</td>" in out.read_text(encoding="utf-8").split("same held-out episodes")[1]


def test_report_sentence_uses_real_episode_count(tmp_path):
    a = _eval_dir(tmp_path, "gpt2", [True] * 10)
    b = _eval_dir(tmp_path, "r2", [True] * 10)
    out = tmp_path / "r.html"
    build({"eval_pre": {"gpt2": a, "gpt2_last": a}, "eval_post": {"r2": b}, "pairs": {"r2": "gpt2"}}, out)
    html = out.read_text(encoding="utf-8")
    assert "With 10 episodes one success moves the overall SR by 10.0 points" in html and "With 30 episodes" not in html
    assert "GPT-2 + BPE (last checkpoint)" in html


def test_report_names_the_ppo_iteration_and_steps_of_each_evaluated_checkpoint(tmp_path):
    import json
    from pathlib import Path
    pre = _eval_dir(tmp_path, "gpt2", [True, False])
    best = _eval_dir(tmp_path, "r2", [True, False])
    last = _eval_dir(tmp_path, "r2_last", [True, True])
    for d, it, steps in ((best, 15, 32865), (last, 29, 61180)):
        f = Path(d) / "summary.json"
        f.write_text(json.dumps({**json.loads(f.read_text()), "ckpt_counters": {"iteration": it, "env_steps": steps}}))
    out = tmp_path / "r.html"
    build({"eval_pre": {"gpt2": pre}, "eval_post": {"r2_last": last, "r2": best}, "pairs": {"r2_last": "gpt2", "r2": "gpt2"}}, out)
    html = out.read_text(encoding="utf-8")
    assert "R2 GPT-2 + PPO, full budget (last checkpoint)" in html
    assert "R2 GPT-2 + PPO, development-selected checkpoint" in html
    assert "61,180 (iteration 29)" in html and "32,865 (iteration 15)" in html
    assert "PPO env steps" in html


def test_report_keeps_ratio_comparison_and_development_experiments_separate(tmp_path):
    r1 = _eval_dir(tmp_path, "r1", [False, True])
    r3 = _eval_dir(tmp_path, "r3", [True, True])
    dev = _eval_dir(tmp_path, "frontier", [True, False, True], prefix="dev")
    out = tmp_path / "r.html"
    build({
        "eval_post": {"r1_last": r1, "r3_last": r3},
        "ratio_pairs": [["r1_last", "r3_last"]],
        "followup": {"Frontier search": dev},
    }, out)
    html = out.read_text(encoding="utf-8")
    comparison = html.split("Effect of the ratio loss on the same held-out episodes")[1]
    assert "+50.0 pp" in comparison
    separate = html.split("Inference-only experiments on development maps")[1]
    assert "Frontier search" in separate and "66.7% (2/3)" in separate
