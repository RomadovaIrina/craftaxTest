#!/usr/bin/env bash
# Train a single outcome-only arm, keeping the original GRPO results separate.
set -euo pipefail
cd "$(dirname "$0")"
export TZ=Europe/Moscow JAX_PLATFORMS=cpu CLAT_STUDENT_PROMPT=student-v3
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
case "$1" in
    regular) lr=3e-6 ;;
    slow) lr=1e-6 ;;
    *) exit 2 ;;
esac
[[ "$2" =~ ^[01]$ ]] || exit 2
name="gpt2_grpo_goal_$1"
base=runs/grpo_goal
tag="${name}_s$2"
mkdir -p "$base"
exec 8>"$base/train.lock"
flock -n 8
note(){ echo "$(date -Is) $tag $*" | tee -a "$base/status.txt"; }
trap 'rc=$?; note "exit=$rc"' EXIT
case $(sha256sum runs/v8/gpt2.pt | cut -d' ' -f1) in
  68a188184ef5577cbf3e41afa5e31fd1de3bf7fabee7d7ecea093ca667189931|59b4758ba66198003907a7c68c493e1a525db235d5d58b0ef299a51af053d494) ;;
  *) echo 'Unexpected SFT checkpoint' >&2; exit 1 ;;
esac
note "train start or resume"
.venv/bin/python -u scripts/train_ppo.py --config configs/grpo_gpt2.json --seed "$2" \
    --set "name=$name" "out_root=$base/ppo" "ppo.lr=$lr" ppo.grpo_score=goal_only \
    >> "$base/$tag.log" 2>&1
.venv/bin/python - "$base/ppo/$tag" "$lr" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
s = json.loads((root / "summary.json").read_text())
c = json.loads((root / "config.json").read_text())
assert not s["smoke"] and s["counters"]["env_steps"] >= 60000
assert s["counters"]["optimizer_steps"] > 0
assert s["init"]["policy_hash"] == "c1ab88ad9b5cef10"
assert c["ppo"]["lr"] == float(sys.argv[2]) and c["ppo"]["grpo_score"] == "goal_only"
rows = [json.loads(line) for line in (root / "log.jsonl").read_text().splitlines()]
assert rows[-1]["env_steps"] == s["counters"]["env_steps"]
for r in rows:
    if not r["iteration"]:
        continue
    assert r["grpo_score"] == "goal_only" and r["signal_groups"] == r["groups_with_mixed_success"]
    assert all(g["scores"] == g["goal_reached"] for g in r["groups"])
    assert abs(r["outcome_mean"] - r["rollout_goal_sr"]) < 1e-7
PY
note "train complete"
