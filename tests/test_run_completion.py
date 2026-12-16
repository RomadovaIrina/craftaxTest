"""Verify the additional assignment stages without running GPU workloads."""

import os
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def launch(tmp_path, *, dry="1", python=None, fail=""):
    return subprocess.run(
        ["bash", str(ROOT / "run_completion.sh")],
        cwd=ROOT,
        env={
            **os.environ,
            "BASE": tmp_path.as_posix(),
            "R": (tmp_path / "out").as_posix(),
            "DRY": dry,
            "PY": python or "python",
            "STUB_FAIL": fail,
        },
        capture_output=True,
        text=True,
    )


def test_dry_run_uses_the_recorded_r1_setup_and_separate_smoke_outputs(tmp_path):
    p = launch(tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    stages = {line.split()[1].rstrip(":"): line
              for line in p.stdout.splitlines() if line.startswith("DRY ")}
    assert list(stages) == [
        "smoke_hnet", "smoke_eval_hnet", "pretrain_hnet", "eval_hnet_pre_best",
        "eval_hnet_pre_last", "smoke_r3", "verify_smoke_r3", "ppo_r3",
        "eval_r3_post_last", "eval_r3_post",
    ]
    assert "--smoke" in stages["smoke_hnet"] and "/smoke/pretrain" in stages["smoke_hnet"]
    assert "configs/eval_dev.json" in stages["smoke_eval_hnet"]
    assert "--smoke" in stages["smoke_r3"] and "/smoke/ppo" in stages["smoke_r3"]
    assert "pretrain/hybrid_s0/best.pt" in stages["ppo_r3"]
    assert "budget_env_steps=60000" in stages["ppo_r3"]
    assert "configs/ppo_r3_hybrid_ratio.json" in stages["ppo_r3"]
    assert "configs/eval_final.json" in stages["eval_hnet_pre_best"]
    assert "r3_hybrid_ppo_ratio_s0/last.pt" in stages["eval_r3_post_last"]
    assert "r3_hybrid_ppo_ratio_s0/best.pt" in stages["eval_r3_post"]
    assert "train_gpt2" not in p.stdout and "train_hybrid" not in p.stdout


def test_independent_branch_continues_after_smoke_failure_and_resumes(tmp_path):
    (tmp_path / "runs/final").mkdir(parents=True)
    fake = tmp_path / "stub-python"
    fake.write_text(
        '#!/usr/bin/env bash\n'
        'if [ "$1" = -c ]; then echo 60000; exit 0; fi\n'
        'if [ -n "$STUB_FAIL" ] && [[ "$*" == *"$STUB_FAIL"* ]]; then exit 1; fi\n',
        encoding="utf-8", newline="\n",
    )
    fake.chmod(0o755)
    p = launch(tmp_path, dry="0", python=fake.as_posix(), fail="hnet.json --smoke")
    assert p.returncode != 0, p.stdout + p.stderr
    assert "smoke_hnet: FAILED" in p.stdout and "ppo_r3: OK" in p.stdout
    out = tmp_path / "out"
    assert not (out / ".stages/pretrain_hnet.ok").exists()
    assert (out / "results_completion.tar.gz").exists()
    assert not (tmp_path / "runs/final/.pid").exists()

    p = launch(tmp_path, dry="0", python=fake.as_posix())
    assert p.returncode == 0, p.stdout + p.stderr
    assert "pretrain_hnet: OK" in p.stdout and "ppo_r3: already done" in p.stdout
