#!/usr/bin/env bash
# Final run: freeze the dataset, pretrain both students, evaluate, PPO (R2 then R1), evaluate again.
# Staged and resumable: every finished stage leaves $R/.stages/<name>.ok and is skipped on rerun.
#
#   nohup bash run_final.sh > run_final.out 2>&1 &      then copy back $R/results_final.tar.gz
#
# Markers are in $R/.stages. To redo a stage, delete its .ok AND the .ok of every stage that depends on it
#   (eval_* and ppo_* depend on pretrain_*; eval_*_post depend on ppo_*).
# Never start a second copy while one is running (a $R/.pid guard refuses it).
#
# Environment: AUDIT (audit sample dir, default audit/dataset), DS (dataset store), ZS (zero-shot store; stage skipped if absent), R (results root), PY,
#   PPO_STEPS, NEED (complete episodes required), ALLOW_PARTIAL=1 (go on with fewer), DRY=1 (print commands only).
set -uo pipefail
cd "$(dirname "$0")"
PY="${PY:-.venv/bin/python}"
DS="${DS:-data/teacher_v4/dataset}"
ZS="${ZS:-data/teacher_v4/zeroshot}"
R="${R:-runs/final}"
AUDIT="${AUDIT:-audit/dataset}"
PPO_STEPS="${PPO_STEPS:-60000}"
NEED="${NEED:-1000}"
ALLOW_PARTIAL="${ALLOW_PARTIAL:-0}"
DRY="${DRY:-0}"
LOG="$R/logs"; MARK="$R/.stages"
mkdir -p "$R" "$MARK"
[ "$DRY" = 1 ] || mkdir -p "$LOG"
if [ "$DRY" != 1 ]; then
  if [ -f "$R/.pid" ] && kill -0 "$(cat "$R/.pid")" 2>/dev/null; then
    echo "run_final.sh is already running (pid $(cat "$R/.pid")); not starting a second one"
    exit 1
  fi
  echo "$$" > "$R/.pid"
  trap '[ "$(cat "$R/.pid" 2>/dev/null)" = "$$" ] && rm -f "$R/.pid"' EXIT
fi
ALL="stats_dataset stats_zeroshot teacher_stalls audit_sample pretrain_gpt2 pretrain_hybrid eval_gpt2_pre_best eval_gpt2_pre_last eval_hybrid_pre_best eval_hybrid_pre_last ppo_r2 ppo_r1 eval_r2_post eval_r2_post_last eval_r1_post eval_r1_post_last"

note() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/status.txt"; }
stage() {  # stage <name> <command...>
  local name="$1"; shift
  [ -f "$MARK/$name.ok" ] && { note "$name: already done"; return 0; }
  if [ "$DRY" = 1 ]; then echo "DRY $name: $*"; return 0; fi
  local s; s=$(date +%s)
  echo "=== $(date '+%F %T') attempt: $*" >> "$LOG/$name.log"
  if "$@" >> "$LOG/$name.log" 2>&1; then touch "$MARK/$name.ok"; note "$name: OK ($(( ($(date +%s) - s) / 60 )) min)"
  else note "$name: FAILED (see $LOG/$name.log)"; return 1; fi
}
# stage_dep <required stage> <name> <command...>: runs only if the required stage finished (dry runs print the full order)
stage_dep() {
  local dep="$1"; shift
  if [ "$DRY" = 1 ] || [ -f "$MARK/$dep.ok" ] || [ -f "$MARK/$1.ok" ]; then stage "$@"
  else note "$1: SKIPPED (missing $MARK/$dep.ok)"; fi
}

# ---------------------------------------------------------------- 1. freeze the dataset
HAVE=$("$PY" -c "
import json, sys
from pathlib import Path
n = 0
for m in Path(sys.argv[1], 'episodes').glob('*/meta.json'):
    try: n += json.loads(m.read_text()).get('status') == 'complete'
    except Exception: pass
print(n)" "$DS")
HAVE="${HAVE:-0}"
note "dataset $DS: $HAVE complete episodes (need $NEED)"

if [ "$HAVE" -lt "$NEED" ] && [ "$ALLOW_PARTIAL" != 1 ]; then
  note "$((NEED - HAVE)) missing of $NEED: rerun the collect command (it resumes) or set ALLOW_PARTIAL=1"
  exit 1
fi

stage stats_dataset "$PY" scripts/dataset_stats.py --store "$DS" --out "$R/stats/dataset.json"
if [ -d "$ZS" ]; then stage stats_zeroshot "$PY" scripts/dataset_stats.py --store "$ZS" --out "$R/stats/zeroshot.json"
else note "stats_zeroshot: SKIPPED (no $ZS)"; fi
stage teacher_stalls "$PY" scripts/teacher_stalls.py --store "$DS" --out "$R/stats/teacher_stalls.md"
stage audit_sample "$PY" scripts/audit.py sample --store "$DS" --n 200 --out "$AUDIT"

# ---------------------------------------------------------------- 2. pretrain both students
for a in gpt2 hybrid; do
  stage "pretrain_$a" "$PY" scripts/pretrain.py --config "configs/pretrain_$a.json" --set "data_root=$DS" "out_root=$R/pretrain"
done

# ---------------------------------------------------------------- 3. evaluate before RL
for a in gpt2 hybrid; do for c in best last; do
  stage_dep "pretrain_$a" "eval_${a}_pre_$c" "$PY" scripts/evaluate.py --ckpt "$R/pretrain/${a}_s0/$c.pt" --config configs/eval_final.json --out "$R/eval/${a}_pre_$c"
done; done

# ---------------------------------------------------------------- 4. PPO, R2 then R1
stage_dep pretrain_gpt2 ppo_r2 "$PY" scripts/train_ppo.py --config configs/ppo_r2_gpt2.json --set "init_ckpt=$R/pretrain/gpt2_s0/best.pt" "out_root=$R/ppo" "budget_env_steps=$PPO_STEPS"
stage_dep pretrain_hybrid ppo_r1 "$PY" scripts/train_ppo.py --config configs/ppo_r1_hybrid.json --set "init_ckpt=$R/pretrain/hybrid_s0/best.pt" "out_root=$R/ppo" "budget_env_steps=$PPO_STEPS"

# ---------------------------------------------------------------- 5. evaluate after RL
# last.pt is the policy after the whole interaction budget (the before/after comparison at equal budget);
# best.pt is an earlier iteration picked on development episodes and is reported next to it.
for x in "r2 r2_gpt2_ppo_s0" "r1 r1_hybrid_ppo_s0"; do
  set -- $x
  stage_dep "ppo_$1" "eval_$1_post" "$PY" scripts/evaluate.py --ckpt "$R/ppo/$2/best.pt" --config configs/eval_final.json --out "$R/eval/$1_post"
  stage_dep "ppo_$1" "eval_$1_post_last" "$PY" scripts/evaluate.py --ckpt "$R/ppo/$2/last.pt" --config configs/eval_final.json --out "$R/eval/$1_post_last"
done

[ "$DRY" = 1 ] && { note "dry run: nothing executed"; exit 0; }

# ---------------------------------------------------------------- packaging
for s in $ALL; do [ -f "$MARK/$s.ok" ] || note "MISSING: $s"; done
tar --force-local -czf "$R/results_final.tar.gz" --exclude='*.pt' --exclude='results_final.tar.gz' --exclude='labels*.csv' --ignore-failed-read "$R" "$AUDIT" 2>/dev/null
note "done; copy back $R/results_final.tar.gz ($(du -h "$R/results_final.tar.gz" | cut -f1))"
