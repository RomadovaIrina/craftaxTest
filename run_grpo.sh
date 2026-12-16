#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export TZ=Europe/Moscow JAX_PLATFORMS=cpu CLAT_STUDENT_PROMPT=student-v3
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
base=runs/grpo
mkdir -p "$base"
exec 9>"$base/queue.lock"
flock -n 9
py=.venv/bin/python
run="$base/ppo/gpt2_verl_grpo_s0"
note(){ echo "$(date -Is) $*" | tee -a "$base/status.txt"; }
trap 'rc=$?; note "exit=$rc"' EXIT
case $(sha256sum runs/v8/gpt2.pt | cut -d' ' -f1) in
  68a188184ef5577cbf3e41afa5e31fd1de3bf7fabee7d7ecea093ca667189931|59b4758ba66198003907a7c68c493e1a525db235d5d58b0ef299a51af053d494) ;;
  *) echo 'Unexpected SFT checkpoint' >&2; exit 1 ;;
esac
note "GRPO train start or resume"
"$py" -u scripts/train_ppo.py --config configs/grpo_gpt2.json >> "$base/train.log" 2>&1
"$py" - "$run" <<'PY'
import json,sys
from pathlib import Path
d=Path(sys.argv[1])
s=json.loads((d/"summary.json").read_text())
assert not s["smoke"] and s["counters"]["env_steps"] >= 60000
assert s["counters"]["optimizer_steps"] > 0
assert s["init"]["policy_hash"]=="c1ab88ad9b5cef10"
assert s["init"]["frozen_params"]>0
PY
note "GRPO trained"
for ck in last best; do
    out="$base/eval/$ck"
    if [[ ! -f "$out/summary.json" ]]; then
        note "eval $ck started"
        "$py" -u scripts/evaluate.py --ckpt "$run/$ck.pt" --config configs/eval_final.json --out "$out" --set device=cuda > "$base/eval_$ck.log" 2>&1
    fi
    "$py" - "$out" <<'PY'
import json,sys
from pathlib import Path
d=Path(sys.argv[1])
s=json.loads((d/"summary.json").read_text())
assert s["n_episodes"]==100 and s["student_prompt_version"]=="student-v3"
expected={r["episode_id"] for r in json.loads(Path("manifests/final_eval.json").read_text())}
rows=[json.loads(line) for line in (d/"episodes.jsonl").read_text().splitlines()]
assert {r["episode_id"] for r in rows}==expected and len(rows)==len(expected)==100
assert abs(sum(r["goal_reached"] for r in rows)/100-s["goal_sr_overall"]) < 1e-8
PY
    note "eval $ck complete"
done
tar -czf "$base/results.tar.gz.part" "$run" "$base/eval" "$base/status.txt" "$base/train.log" \
    configs/grpo_gpt2.json configs/eval_final.json manifests/{dev,final_eval}.json \
    scripts/{train_ppo,evaluate}.py src/clat/{grpo,ppo,verl_grpo}.py src/clat/VERL_LICENSE run_grpo.sh
mv "$base/results.tar.gz.part" "$base/results.tar.gz"
note "GRPO complete"
