#!/usr/bin/env bash
# Second PPO revision (docs/ppo_revision.md). Staged and resumable like run_final.sh; uses the pretrained
# students of the final run ($R/pretrain) and writes to $R/ppo_v2.
#
#   nohup bash run_ppo_v2.sh dev   > run_ppo_v2.out 2>&1 &   GPT-2 only: train, then summarise the training log.
#                                                            Uses training rollouts and development maps only.
#   nohup bash run_ppo_v2.sh final > run_ppo_v2.out 2>&1 &   after the settings are fixed: the hybrid run, then the
#                                                            held-out evaluation of both runs. A finished GPT-2
#                                                            run from "dev" is reused, not repeated.
#   then copy back $R/results_ppo_v2.tar.gz
#
#   SEED=1 nohup bash run_ppo_v2.sh dev > run_ppo_v2_s1.out 2>&1 &   the same GPT-2 run with another seed (same
#                                                            training maps, different sampling): how much of a
#                                                            change is run-to-run noise. Its own stages and folder.
#
# Keep the same effective configuration (including PPO_STEPS) between "dev" and "final".
# For a different configuration use a result root with its own PPO stages and the pretrained checkpoints.
# Environment: R (results root, default runs/final), PY, PPO_STEPS (default 200000), SEED (default 0; dev mode only),
#              DRY=1 (print commands only).
set -uo pipefail
cd "$(dirname "$0")"
MODE="${1:-}"
case "$MODE" in dev|final) ;; *) echo "usage: bash run_ppo_v2.sh dev|final   (dev: GPT-2 check on training and development maps; final: hybrid run and held-out evaluation)"; exit 2;; esac
PY="${PY:-.venv/bin/python}"
R="${R:-runs/final}"
PPO_STEPS="${PPO_STEPS:-200000}"
SEED="${SEED:-0}"
case "$SEED" in ''|*[!0-9]*) echo "SEED must be a non-negative integer"; exit 2;; esac
[ "$MODE" = final ] && [ "$SEED" != 0 ] && { echo "final mode runs seed 0 only (the compared pair); use SEED with dev"; exit 2; }
SFX=""; [ "$SEED" != 0 ] && SFX="_s$SEED"
DRY="${DRY:-0}"
LOG="$R/logs"; MARK="$R/.stages"
mkdir -p "$R" "$MARK"
[ "$DRY" = 1 ] || mkdir -p "$LOG"
if [ "$DRY" != 1 ]; then
  if [ -f "$R/.pid" ] && kill -0 "$(cat "$R/.pid")" 2>/dev/null; then
    echo "a run script is already running in $R (pid $(cat "$R/.pid")); not starting a second one"
    exit 1
  fi
  echo "$$" > "$R/.pid"
  trap '[ "$(cat "$R/.pid" 2>/dev/null)" = "$$" ] && rm -f "$R/.pid"' EXIT
fi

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
stage_dep() {  # stage_dep <required stage> <name> <command...>
  local dep="$1"; shift
  if [ "$DRY" = 1 ] || [ -f "$MARK/$dep.ok" ] || [ -f "$MARK/$1.ok" ]; then stage "$@"
  else note "$1: SKIPPED (missing $MARK/$dep.ok)"; fi
}
train() {  # train <r1|r2> <arch> <config name> <run dir>     (stages ppo_v2_<r>[_s<seed>], diag_v2_<r>[_s<seed>])
  local config="configs/$3.json" st="$1$SFX"
  local overrides=("init_ckpt=$R/pretrain/$2_s0/best.pt" "out_root=$R/ppo_v2" "budget_env_steps=$PPO_STEPS" "seed=$SEED")
  if [ "$DRY" != 1 ] && [ -f "$MARK/ppo_v2_$st.ok" ]; then
    if ! "$PY" - "$config" "$R/ppo_v2/$4/config.json" "${overrides[@]}" <<'PY'
import sys

sys.path.insert(0, "src")
from clat.runs import load_config

config, saved, *overrides = sys.argv[1:]
try:
    actual = load_config(saved)
    expected = load_config(config, overrides)
except (OSError, ValueError) as error:
    sys.exit(str(error))
missing = object()
changed = sorted(key for key in actual.keys() | expected.keys()
                 if actual.get(key, missing) != expected.get(key, missing))
if changed:
    sys.exit("Configuration differs in " + ", ".join(changed))
PY
    then
      note "Cannot reuse ppo_v2_$st with the requested configuration."
      exit 1
    fi
  fi
  stage "ppo_v2_$st" "$PY" scripts/train_ppo.py --config "$config" --set "${overrides[@]}"
  stage_dep "ppo_v2_$st" "diag_v2_$st" "$PY" scripts/ppo_diagnose.py --log "$R/ppo_v2/$4/log.jsonl" --name "$4" --out "$R/stats/ppo_v2_$st.md"
}

ALL="ppo_v2_r2$SFX diag_v2_r2$SFX"
train r2 gpt2 ppo_v2_r2_gpt2 "r2_gpt2_ppo_v2_s$SEED"
if [ "$MODE" = final ]; then
  ALL="$ALL ppo_v2_r1 diag_v2_r1 eval_v2_r2_post_last eval_v2_r2_post eval_v2_r1_post_last eval_v2_r1_post stats_v2_deaths"
  train r1 hybrid ppo_v2_r1_hybrid r1_hybrid_ppo_v2_s0
  # last.pt = the policy after the whole interaction budget (the result); best.pt = development-selected, reported next to it
  for x in "r2 r2_gpt2_ppo_v2_s0" "r1 r1_hybrid_ppo_v2_s0"; do
    set -- $x
    stage_dep "ppo_v2_$1" "eval_v2_$1_post_last" "$PY" scripts/evaluate.py --ckpt "$R/ppo_v2/$2/last.pt" --config configs/eval_final.json --out "$R/eval/v2_$1_post_last"
    stage_dep "ppo_v2_$1" "eval_v2_$1_post" "$PY" scripts/evaluate.py --ckpt "$R/ppo_v2/$2/best.pt" --config configs/eval_final.json --out "$R/eval/v2_$1_post"
  done
  # how the failed episodes of the four evaluations ended, per goal (description only)
  stage_dep eval_v2_r1_post stats_v2_deaths "$PY" scripts/death_causes.py --out "$R/stats/deaths_v2.md"     --eval "$R/eval/v2_r2_post_last" "$R/eval/v2_r2_post" "$R/eval/v2_r1_post_last" "$R/eval/v2_r1_post"
fi

[ "$DRY" = 1 ] && { note "dry run: nothing executed"; exit 0; }
missing=0
for s in $ALL; do
  if [ ! -f "$MARK/$s.ok" ]; then
    note "MISSING: $s"
    missing=1
  fi
done
shopt -s nullglob
evals=()
[ "$MODE" = final ] && evals=("$R"/eval/v2_*)
files=()
for path in "$R/ppo_v2" "$R/stats" "$R/status.txt" "$LOG" "${evals[@]}"; do
  [ ! -e "$path" ] || files+=("$path")
done
archive="$R/results_ppo_v2.tar.gz"
if ! tar --force-local --no-unquote -czf "$archive.tmp" --exclude='*.pt' -- "${files[@]}" || ! mv -f "$archive.tmp" "$archive"; then
  note "FAILED to package $archive"
  exit 1
fi
if [ "$missing" = 1 ]; then
  note "Incomplete ($MODE); partial results in $archive"
  exit 1
fi
note "done ($MODE); copy back $R/results_ppo_v2.tar.gz ($(du -h "$R/results_ppo_v2.tar.gz" | cut -f1))"
