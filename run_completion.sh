#!/usr/bin/env bash
# Run the two missing assignment experiments using the original R1 checkout.
# BASE must contain the existing run_final.sh data, checkpoints and environment.
# DRY=1 prints the stage order. Run again with identical paths to resume.
set -uo pipefail
ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
R="${R:-runs/completion}"
[[ "$R" = /* || "$R" = [A-Za-z]:/* ]] || R="$ROOT/$R"
mkdir -p "$R" || exit 1
R=$(cd "$R" && pwd) || exit 1
cd "${BASE:-$ROOT}" || exit 1
BASE="$PWD"
PY="${PY:-$BASE/.venv/bin/python}"
DS="${DS:-data/teacher/dataset}"
DRY="${DRY:-0}"
export CLAT_STUDENT_PROMPT=student-v3 PYTHONUNBUFFERED=1

MAIN="$BASE/runs/final"
MARK="$R/.stages"
LOG="$R/logs"
LOCK="$MAIN/.pid"
HNET="$ROOT/configs/pretrain_hnet.json"
R3="$ROOT/configs/ppo_r3_hybrid_ratio.json"
START="runs/final/pretrain/hybrid_s0/best.pt"
BUDGET=60000
failed=0

note() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$R/status.txt"; }

if [ "$DRY" != 1 ]; then
  mkdir -p "$LOG" "$MARK" || exit 1
  if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then
    note "A GPU run is already active (pid $(cat "$LOCK"))."
    exit 1
  fi
  echo "$$" > "$LOCK" || exit 1
  trap '[ "$(cat "$LOCK" 2>/dev/null)" = "$$" ] && rm -f "$LOCK"' EXIT

  if ! BUDGET=$("$PY" -c '
import json
import sys
from pathlib import Path

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

data, hnet_path, r3_path, start = sys.argv[1:]
base = Path("runs/final")
r1 = read(base / "ppo/r1_hybrid_ppo_s0/config.json")
hybrid = read(base / "pretrain/hybrid_s0/config.json")
hnet, r3 = read(hnet_path), read(r3_path)
if r1["init_ckpt"] != start or not Path(start).is_file():
    sys.exit("R1 initial checkpoint is missing or differs from the planned R3 start")
budget = r1["budget_env_steps"]
if budget != 60_000:
    sys.exit(f"Expected archived R1 budget of 60000 steps, got {budget}")
if (r1["ppo"]["lambda_ratio"], r3["ppo"]["lambda_ratio"]) != (0.0, 0.03):
    sys.exit("Unexpected R1 or R3 ratio-loss coefficient")
r1["ppo"]["lambda_ratio"] = r3["ppo"]["lambda_ratio"]
for key in ("_note", "name", "init_ckpt", "out_root", "budget_env_steps"):
    r1.pop(key, None)
    r3.pop(key, None)
if r1 != r3:
    sys.exit("R3 differs from the recorded R1 training config beyond the ratio coefficient")
if hnet["train"] != hybrid["train"] or hnet["max_example_bytes"] != hybrid["max_example_bytes"]:
    sys.exit("H-Net and the original hybrid have different supervised training settings")
expected = {r["episode_id"]: r for r in read("manifests/dataset.json")}
metas = [read(p) for p in Path(data, "episodes").glob("*/meta.json")]
if len(expected) != 1000 or len(metas) != 1000 or {m["episode_id"] for m in metas} != expected.keys():
    sys.exit("The frozen dataset must contain all 1000 manifest episodes")
for m in metas:
    episode_id = m["episode_id"]
    row = expected[episode_id]
    if m["status"] != "complete" or any(m[k] != row[k] for k in ("split", "goal", "map_seed", "env_seed")):
        sys.exit(f"Dataset metadata does not match the manifest for {episode_id}")
print(budget)
' "$DS" "$HNET" "$R3" "$START" 2>"$LOG/check_inputs.log"); then
    note "Input check failed. See $LOG/check_inputs.log."
    cat "$LOG/check_inputs.log"
    exit 1
  fi
  note "Frozen 1,000-episode dataset and original R1 configuration verified."
fi

stage() {
  local name="$1" start
  shift
  if [ "$DRY" = 1 ]; then
    printf 'DRY %s:' "$name"
    printf ' %q' "$@"
    printf '\n'
    return 0
  fi
  if [ -f "$MARK/$name.ok" ]; then
    note "$name: already done"
    return 0
  fi
  start=$SECONDS
  {
    printf '=== %s:' "$(date '+%F %T')"
    printf ' %q' "$@"
    printf '\n'
  } >> "$LOG/$name.log"
  if "$@" >> "$LOG/$name.log" 2>&1; then
    touch "$MARK/$name.ok"
    note "$name: OK ($(( (SECONDS - start) / 60 )) min)"
  else
    note "$name: FAILED (see $LOG/$name.log)"
    failed=1
    return 1
  fi
}

if stage smoke_hnet "$PY" scripts/pretrain.py --config "$HNET" --smoke \
      --set "data_root=$DS" "out_root=$R/smoke/pretrain" device=cuda &&
   stage smoke_eval_hnet "$PY" scripts/evaluate.py --ckpt "$R/smoke/pretrain/hnet_SMOKE_s0/best.pt" \
      --config configs/eval_dev.json --out "$R/smoke/eval_hnet" --limit 2 \
      --set protocol.max_steps=6 batch_envs=2 device=cuda &&
   stage pretrain_hnet "$PY" scripts/pretrain.py --config "$HNET" \
      --set "data_root=$DS" "out_root=$R/pretrain" device=cuda; then
  for checkpoint in best last; do
    stage "eval_hnet_pre_$checkpoint" "$PY" scripts/evaluate.py \
      --ckpt "$R/pretrain/hnet_s0/$checkpoint.pt" --config configs/eval_final.json \
      --out "$R/eval/hnet_pre_$checkpoint" --set device=cuda
  done
fi

if stage smoke_r3 "$PY" scripts/train_ppo.py --config "$R3" --smoke \
      --set "init_ckpt=$START" "out_root=$R/smoke/ppo" episodes_per_iter=4 batch_envs=4 device=cuda &&
   stage verify_smoke_r3 "$PY" -c '
import json
import math
import sys
from pathlib import Path

original, smoke = map(Path, sys.argv[1:])
r1 = json.loads((original / "init.json").read_text(encoding="utf-8"))
r3 = json.loads((smoke / "init.json").read_text(encoding="utf-8"))
summary = json.loads((smoke / "summary.json").read_text(encoding="utf-8"))
rows = [json.loads(line) for line in (smoke / "log.jsonl").read_text(encoding="utf-8").splitlines()]
losses = [r["ratio_loss"] for r in rows if r.get("ratio_loss") is not None]
keys = ("policy_hash", "value_head_hash", "value_init_seed", "trainable_params", "frozen_params")
if any(r1[k] != r3[k] for k in keys):
    sys.exit("R3 smoke test starts from different weights or trains different parameters than R1")
if not summary["smoke"] or summary["counters"]["optimizer_steps"] < 2:
    sys.exit("R3 smoke test did not apply at least two optimizer steps")
if not losses or not all(math.isfinite(x) and x > 0 for x in losses):
    sys.exit("R3 smoke test did not record finite positive ratio loss")
print("R1 and R3 start from the same weights and value head. Smoke ratio losses:", losses)
' "$MAIN/ppo/r1_hybrid_ppo_s0" "$R/smoke/ppo/r3_hybrid_ppo_ratio_SMOKE_s0" &&
   stage ppo_r3 "$PY" scripts/train_ppo.py --config "$R3" \
      --set "init_ckpt=$START" "out_root=$R/ppo" "budget_env_steps=$BUDGET" device=cuda; then
  stage eval_r3_post_last "$PY" scripts/evaluate.py \
    --ckpt "$R/ppo/r3_hybrid_ppo_ratio_s0/last.pt" --config configs/eval_final.json \
    --out "$R/eval/r3_post_last" --set device=cuda
  stage eval_r3_post "$PY" scripts/evaluate.py \
    --ckpt "$R/ppo/r3_hybrid_ppo_ratio_s0/best.pt" --config configs/eval_final.json \
    --out "$R/eval/r3_post" --set device=cuda
fi

[ "$DRY" = 1 ] && exit 0

files=(status.txt logs .stages)
for path in pretrain ppo eval; do
  [ ! -d "$R/$path" ] || files+=("$path")
done
archive="$R/results_completion.tar.gz"
if ! tar --force-local -czf "$archive.tmp" -C "$R" --exclude='*.pt' -- "${files[@]}" ||
   ! mv -f "$archive.tmp" "$archive"; then
  note "Failed to write $archive."
  exit 1
fi
if [ "$failed" != 0 ]; then
  note "Incomplete. Copy $archive for the logs, or rerun the same command to resume."
  exit 1
fi
note "Done. Copy $archive."
