import os, subprocess, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def run(tmp_path, n_complete, **env):
    ds = tmp_path / "ds" / "episodes"
    for i in range(n_complete):
        d = ds / f"e{i:04d}"; d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps({"status": "complete", "split": "train"}))
    e = {**os.environ, "DRY": "1", "DS": str(tmp_path / "ds"), "R": str(tmp_path / "out"),
         "ZS": str(tmp_path / "nozs"), "PY": Path(sys.executable).as_posix(), **env}
    return subprocess.run(["bash", str(ROOT / "run_final.sh")], capture_output=True, text=True, env=e, cwd=ROOT)

def test_dry_run_lists_stages_in_spec_order(tmp_path):
    p = run(tmp_path, 3, NEED="3")
    names = [l.split()[1].rstrip(":") for l in p.stdout.splitlines() if l.startswith("DRY ")]
    assert names == ["stats_dataset", "teacher_stalls", "audit_sample", "pretrain_gpt2", "pretrain_hybrid",
                     "eval_gpt2_pre_best", "eval_gpt2_pre_last", "eval_hybrid_pre_best", "eval_hybrid_pre_last",
                     "ppo_r2", "ppo_r1", "eval_r2_post", "eval_r2_post_last", "eval_r1_post", "eval_r1_post_last"]
    assert names.index("ppo_r2") < names.index("ppo_r1")
    assert "budget_env_steps=60000" in p.stdout

def test_full_budget_ppo_checkpoints_are_evaluated(tmp_path):
    # the policy after the whole interaction budget is last.pt; best.pt is an earlier, dev-selected iteration
    lines = {l.split()[1].rstrip(":"): l for l in run(tmp_path, 3, NEED="3").stdout.splitlines() if l.startswith("DRY ")}
    for r, d in (("r2", "r2_gpt2_ppo_s0"), ("r1", "r1_hybrid_ppo_s0")):
        assert f"ppo/{d}/last.pt" in lines[f"eval_{r}_post_last"] and f"eval/{r}_post_last" in lines[f"eval_{r}_post_last"]
        assert f"ppo/{d}/best.pt" in lines[f"eval_{r}_post"]

def test_new_stage_runs_alone_when_the_rest_is_done(tmp_path):
    real(tmp_path)
    for r in ("r2", "r1"):
        (tmp_path / "out" / ".stages" / f"eval_{r}_post_last.ok").unlink()
    p = real(tmp_path)
    assert "eval_r1_post: already done" in p.stdout and "eval_r1_post_last: OK" in p.stdout
    assert "MISSING: eval" not in p.stdout and "MISSING: ppo" not in p.stdout

def test_incomplete_store_stops_before_pretraining(tmp_path):
    p = run(tmp_path, 2, NEED="3")
    assert p.returncode != 0 and "1 missing" in p.stdout + p.stderr and "pretrain_gpt2" not in p.stdout
    assert "pretrain_gpt2" in run(tmp_path, 2, NEED="3", ALLOW_PARTIAL="1").stdout

def test_finished_stages_are_skipped(tmp_path):
    marks = tmp_path / "out" / ".stages"; marks.mkdir(parents=True)
    (marks / "pretrain_gpt2.ok").touch()
    p = run(tmp_path, 3, NEED="3")
    assert "DRY pretrain_gpt2" not in p.stdout and "pretrain_gpt2: already done" in p.stdout


def real(tmp_path, fail=None, count=3, **env):
    """Real mode (DRY=0) with a stub interpreter: exits 1 when its arguments match `fail`, 0 otherwise."""
    stub = tmp_path / "stubpy"
    lines = ['#!/usr/bin/env bash',
             '[ "$1" = "-c" ] && { echo "$STUB_COUNT"; exit 0; }',
             '[ -n "$STUB_FAIL" ] && [[ "$*" =~ $STUB_FAIL ]] && { echo boom; exit 1; }',
             'echo ok; exit 0', '']
    stub.write_text("\n".join(lines), newline="\n")
    stub.chmod(0o755)
    e = {**os.environ, "DRY": "0", "DS": str(tmp_path / "ds"), "R": str(tmp_path / "out"), "ZS": str(tmp_path / "nozs"),
         "PY": stub.as_posix(), "NEED": "3", "AUDIT": (tmp_path / "audit").as_posix(), "STUB_COUNT": str(count), "STUB_FAIL": fail or "", **env}
    return subprocess.run(["bash", str(ROOT / "run_final.sh")], capture_output=True, text=True, env=e, cwd=ROOT)

def marks(tmp_path):
    return {f.stem for f in (tmp_path / "out" / ".stages").glob("*.ok")}

def test_gate_runs_before_any_stage(tmp_path):
    p = real(tmp_path, count=2)
    assert p.returncode != 0 and "1 missing" in p.stdout and marks(tmp_path) == set()

def test_r1_failure_skips_its_post_eval_and_is_reported(tmp_path):
    p = real(tmp_path, fail="ppo_r1_hybrid")
    m = marks(tmp_path)
    assert "ppo_r2" in m and "eval_r2_post" in m
    assert "ppo_r1" not in m and "eval_r1_post" not in m
    assert "MISSING: ppo_r1" in p.stdout and "MISSING: eval_r1_post" in p.stdout
    assert (tmp_path / "out" / "logs" / "ppo_r1.log").exists()
    assert (tmp_path / "out" / "results_final.tar.gz").exists()

def test_pretrain_failure_blocks_dependants_only(tmp_path):
    p = real(tmp_path, fail="pretrain_gpt2")
    m = marks(tmp_path)
    assert not ({"pretrain_gpt2", "eval_gpt2_pre_best", "eval_gpt2_pre_last", "ppo_r2", "eval_r2_post"} & m)
    assert {"pretrain_hybrid", "eval_hybrid_pre_best", "eval_hybrid_pre_last", "ppo_r1", "eval_r1_post"} <= m
    assert "eval_gpt2_pre_best: SKIPPED" in p.stdout

def test_rerun_skips_finished_and_appends_log(tmp_path):
    real(tmp_path, fail="ppo_r1_hybrid")
    p = real(tmp_path, fail="ppo_r1_hybrid")
    assert "ppo_r2: already done" in p.stdout
    log = (tmp_path / "out" / "logs" / "ppo_r1.log").read_text()
    assert log.count("=== ") == 2
    p = real(tmp_path)
    assert "ppo_r1" in marks(tmp_path) and "eval_r1_post" in marks(tmp_path)

def test_second_instance_is_refused(tmp_path):
    # a live process with a bash-visible pid (Git Bash's kill -0 does not see arbitrary Windows pids)
    sleeper = subprocess.Popen(["bash", "-c", "echo $$; sleep 30"], stdout=subprocess.PIPE, text=True)
    try:
        pid = sleeper.stdout.readline().strip()
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / ".pid").write_text(pid + "\n")
        p = real(tmp_path)
        assert p.returncode != 0
        assert f"run_final.sh is already running (pid {pid}); not starting a second one" in p.stdout
        assert marks(tmp_path) == set()
        assert (tmp_path / "out" / ".pid").read_text().strip() == pid
    finally:
        sleeper.terminate(); sleeper.wait()

def test_stale_pid_does_not_block_and_is_removed(tmp_path):
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / ".pid").write_text("999999\n")
    p = real(tmp_path)
    assert p.returncode == 0 and "already running" not in p.stdout
    assert "eval_r1_post" in marks(tmp_path)
    assert not (tmp_path / "out" / ".pid").exists()

def test_blank_audit_labels_are_not_shipped(tmp_path):
    import tarfile
    audit = tmp_path / "audit"; audit.mkdir()
    (audit / "labels.csv").write_text("id,label\n")
    (audit / "sample.jsonl").write_text("{}\n")
    p = real(tmp_path)
    assert p.returncode == 0
    with tarfile.open(tmp_path / "out" / "results_final.tar.gz") as t:
        names = [n.rsplit("/", 1)[-1] for n in t.getnames()]
    assert "sample.jsonl" in names and "labels.csv" not in names
