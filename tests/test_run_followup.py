"""Server script of the follow-up experiments (dry mode) and the fixed rule that picks settings."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sh(tmp_path, **env):
    e = {**os.environ, "DRY": "1", "R": str(tmp_path / "out"), "PY": Path(sys.executable).as_posix(), **env}
    return subprocess.run(["bash", str(ROOT / "run_followup.sh")], capture_output=True, text=True, env=e, cwd=ROOT)


def dry(p):
    return {l.split()[1].rstrip(":"): l for l in p.stdout.splitlines() if l.startswith("DRY ")}


def test_follow_up_runs_only_on_development_maps(tmp_path):
    p = sh(tmp_path)
    d = dry(p)
    assert p.returncode == 0, p.stdout + p.stderr
    assert "eval_final" not in p.stdout and "final_eval" not in p.stdout
    for f in ("run_followup.sh", "scripts/pick_setting.py", "scripts/compare_runs.py", "scripts/search_stats.py",
              "scripts/death_causes.py", "src/clat/rules.py", "src/clat/explore.py", "src/clat/slot.py", "src/clat/compare.py"):
        text = (ROOT / f).read_text(encoding="utf-8")
        assert "eval_final" not in text and "final_eval" not in text, f
    assert list(d)[:3] == ["fu_free_dev", "fu_ctrl_dev", "fu_ctrl_large"] and list(d)[-1] == "fu_compare"
    assert "slot.rule" not in d["fu_free_dev"] and "configs/eval_dev.json" in d["fu_free_dev"]
    assert "slot.rule=control" in d["fu_ctrl_large"] and "configs/eval_dev_large.json" in d["fu_ctrl_large"]
    assert "slot.tau=0.25" in d["fu_tau_025_large"] and "slot.beta=4" in d["fu_front_stone_b4_dev"]
    assert "slot.weighted=true" in d["fu_front_stone_b4_dev"] and "slot.weighted=false" in d["fu_front_plain_b1_dev"]
    assert sum(k.endswith("_large") for k in d) == 9
    assert "slot.rule=survival slot.beta=1000 slot.sleep=true" in d["fu_surv_sleep_dev"] and "slot.sleep=false" in d["fu_surv_nosleep_dev"]
    assert "pick_surv.json" in d["fu_surv_large"] and "death_causes.py" in d["fu_deaths"]
    assert "pretrain/gpt2_s0/best.pt" in d["fu_ctrl_dev"] and "--limit" not in d["fu_ctrl_dev"]


def test_chosen_settings_travel_as_files_and_every_large_run_is_compared(tmp_path):
    d = dry(sh(tmp_path, CKPT="some/other.pt"))
    assert "pick_front_stone.json" in d["fu_pick_front_stone"] and "--slot-from" in d["fu_front_stone_large"]
    assert "pick_front_stone.json" in d["fu_front_stone_large"] and "slot.beta" not in d["fu_front_stone_large"]
    assert "--state-temperature" in d["fu_pick_state_tau"] and "fu_ctrl_dev" in d["fu_pick_state_tau"]
    assert "pick_state_tau.json" in d["fu_state_tau_large"]
    cmp = d["fu_compare"]
    assert "--base" in cmp and cmp.count("/fu_") == 9 and "fu_surv_large" in cmp and "fu_state_tau_large" in cmp
    assert "fu_free_dev" in d["fu_compare_dev"] and "fu_ctrl_dev" in d["fu_compare_dev"]
    assert "--dev-maps" in d["fu_iron"] and "search_stats.py" in d["fu_search"]
    assert "some/other.pt" in d["fu_ctrl_dev"]


def mk(tmp_path, name, sr, slot, manifest="manifests/dev.json"):
    d = tmp_path / name
    d.mkdir()
    (d / "summary.json").write_text(json.dumps({"goal_sr_overall": sr, "slot": slot, "manifest": manifest}), encoding="utf-8")
    return d


def run_pick(*dirs, state_temperature=False):
    out = dirs[0].parent / "pick.json"
    cmd = [sys.executable, str(ROOT / "scripts/pick_setting.py"), "--runs", *map(str, dirs), "--out", str(out)]
    p = subprocess.run(cmd + (["--state-temperature"] if state_temperature else []), capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 0, p.stderr
    return json.loads(out.read_text(encoding="utf-8"))


def test_pick_setting_takes_the_best_and_breaks_ties_by_order(tmp_path):
    a, b, c = (mk(tmp_path, n, sr, {"rule": "frontier", "beta": be}) for n, sr, be in (("a", 0.6, 1), ("b", 0.7, 2), ("c", 0.7, 4)))
    assert run_pick(a, b, c)["slot"]["beta"] == 2
    taus = [mk(tmp_path, f"t{t}", sr, {"rule": "temperature", "tau": t}) for t, sr in ((0.25, 0.5), (0.5, 0.8), (1.5, 0.9), (2.0, 0.3))]
    ctrl = mk(tmp_path, "ctrl", 0.7, {"rule": "control"})
    out = run_pick(*taus, ctrl, state_temperature=True)
    assert (out["slot"]["low"], out["slot"]["high"], out["skip"]) == (0.5, 1.5, False)
    flat = [mk(tmp_path, f"u{t}", 0.1, {"rule": "temperature", "tau": t}) for t in (0.5, 1.5)]
    out = run_pick(flat[0], mk(tmp_path, "ctrl2", 0.7, {"rule": "control"}), flat[1], state_temperature=True)
    assert out["skip"] is True and out["slot"] == {"rule": "state_temperature", "low": 1.0, "high": 1.0}
    tie = [mk(tmp_path, f"v{t}", 0.7, {"rule": "temperature", "tau": t}) for t in (0.25, 0.5, 1.5, 2.0)]
    out = run_pick(*tie, mk(tmp_path, "ctrl3", 0.7, {"rule": "control"}), state_temperature=True)
    assert out["skip"] is True                      # equal scores: the smaller change wins, here no change at all


def test_pick_setting_refuses_runs_on_the_final_maps(tmp_path):
    bad = mk(tmp_path, "bad", 0.9, {"rule": "frontier", "beta": 1}, manifest="manifests/" + "final" + "_eval.json")
    p = subprocess.run([sys.executable, str(ROOT / "scripts/pick_setting.py"), "--runs", str(bad), "--out", str(tmp_path / "o.json")],
                       capture_output=True, text=True, cwd=ROOT)
    assert p.returncode != 0 and not (tmp_path / "o.json").exists()
