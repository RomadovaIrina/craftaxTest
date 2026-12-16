#!/usr/bin/env bash
# Follow-up experiments, phase 1: variants that need no training
# (docs/superpowers/specs/2026-12-09-followup-experiments-design.md). The language model is frozen; a rule chooses
# among the 43 action names at the action point. Development maps only: the final maps are never read.
#
#   nohup bash run_followup.sh > run_followup.out 2>&1 &
#   then copy back $R/results_followup.tar.gz
#
# Staged and resumable like run_final.sh (a finished stage is not repeated). Uses one GPU: start it only when no
# other run script is running in $R.
# Environment: R (results root, default runs/final), CKPT (default $R/pretrain/gpt2_s0/best.pt), PY,
#              DRY=1 (print commands only); for smoke tests only: LIMIT (first N episodes of every manifest),
#              SMOKE_STEPS (episode step limit).
set -uo pipefail
cd "$(dirname "$0")"
PY="${PY:-.venv/bin/python}"
R="${R:-runs/final}"
CKPT="${CKPT:-$R/pretrain/gpt2_s0/best.pt}"
DRY="${DRY:-0}"
LIMIT="${LIMIT:-}"
SMOKE_STEPS="${SMOKE_STEPS:-}"
F="$R/followup"
LOG="$R/logs"; MARK="$R/.stages"
mkdir -p "$R" "$MARK"
[ "$DRY" = 1 ] || mkdir -p "$LOG" "$F"
if [ "$DRY" != 1 ]; then
  if [ -f "$R/.pid" ] && kill -0 "$(cat "$R/.pid")" 2>/dev/null; then
    echo "a run script is already running in $R (pid $(cat "$R/.pid")); not starting a second one"
    exit 1
  fi
  echo "$$" > "$R/.pid"
  trap '[ "$(cat "$R/.pid" 2>/dev/null)" = "$$" ] && rm -f "$R/.pid"' EXIT
  [ -f "$CKPT" ] || { echo "checkpoint $CKPT not found (set CKPT)"; exit 1; }
fi

note() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$R/status.txt"; }
ALL=""
stage() {  # stage <name> <command...>
  local name="$1"; shift
  ALL="$ALL $name"
  [ -f "$MARK/$name.ok" ] && { note "$name: already done"; return 0; }
  if [ "$DRY" = 1 ]; then echo "DRY $name: $*"; return 0; fi
  local s; s=$(date +%s)
  echo "=== $(date '+%F %T') attempt: $*" >> "$LOG/$name.log"
  if "$@" >> "$LOG/$name.log" 2>&1; then touch "$MARK/$name.ok"; note "$name: OK ($(( ($(date +%s) - s) / 60 )) min)"
  else note "$name: FAILED (see $LOG/$name.log)"; return 1; fi
}
have() {  # have <stage>...: every stage is done (always true in a dry run)
  [ "$DRY" = 1 ] && return 0
  local s; for s in "$@"; do [ -f "$MARK/$s.ok" ] || return 1; done
}
after() {  # after "<required stages>" <name> <command...>
  local deps="$1"; shift
  # shellcheck disable=SC2086
  if have $deps || [ -f "$MARK/$1.ok" ]; then stage "$@"
  else ALL="$ALL $1"; note "$1: SKIPPED (needs: $deps)"; fi
}
run_ev() {  # run_ev "<required stages>" <name> <dev|large> <evaluate.py arguments...>   -> $F/<name>
  local deps="$1" name="$2" set="$3"; shift 3
  local config=configs/eval_dev.json; [ "$set" = large ] && config=configs/eval_dev_large.json
  local limit=(); [ -n "$LIMIT" ] && limit=(--limit "$LIMIT")
  local steps=()
  if [ -n "$SMOKE_STEPS" ]; then  # evaluate.py takes one --set list: extend it when the stage already has one
    case " $* " in *" --set "*) steps=("protocol.max_steps=$SMOKE_STEPS");; *) steps=(--set "protocol.max_steps=$SMOKE_STEPS");; esac
  fi
  after "$deps" "$name" "$PY" scripts/evaluate.py --ckpt "$CKPT" --config "$config" --out "$F/$name" "${limit[@]}" "$@" "${steps[@]}"
}

# 1. what the action point itself changes: plain generation against the model's own choice among valid names
run_ev "" fu_free_dev dev
run_ev "" fu_ctrl_dev dev --set slot.rule=control
run_ev "" fu_ctrl_large large --set slot.rule=control

# 2. exploration against exploitation: one temperature for every state, same interaction budget
for t in "025 0.25" "05 0.5" "15 1.5" "20 2.0"; do
  set -- $t
  run_ev "" "fu_tau_$1_dev" dev --set slot.rule=temperature "slot.tau=$2"
  run_ev "" "fu_tau_$1_large" large --set slot.rule=temperature "slot.tau=$2"
done

# 3. moves that reveal useful terrain: strength chosen on dev, the chosen one compared on dev_large
for arm in "plain false" "stone true"; do
  set -- $arm
  runs=()
  for b in 1 2 4; do
    run_ev "" "fu_front_$1_b${b}_dev" dev --set slot.rule=frontier "slot.beta=$b" "slot.weighted=$2"
    runs+=("$F/fu_front_$1_b${b}_dev")
  done
  after "fu_front_$1_b1_dev fu_front_$1_b2_dev fu_front_$1_b4_dev" "fu_pick_front_$1" \
    "$PY" scripts/pick_setting.py --runs "${runs[@]}" --out "$F/pick_front_$1.json"
  run_ev "fu_pick_front_$1" "fu_front_$1_large" large --slot-from "$F/pick_front_$1.json"
done

# 4. state-dependent temperature: low and high taken from the fixed-temperature runs on dev
after "fu_ctrl_dev fu_tau_025_dev fu_tau_05_dev fu_tau_15_dev fu_tau_20_dev" fu_pick_state_tau \
  "$PY" scripts/pick_setting.py --state-temperature --out "$F/pick_state_tau.json" \
  --runs "$F/fu_tau_025_dev" "$F/fu_tau_05_dev" "$F/fu_ctrl_dev" "$F/fu_tau_15_dev" "$F/fu_tau_20_dev"
SKIP_STATE=0
if [ "$DRY" != 1 ] && [ -f "$F/pick_state_tau.json" ] && \
   "$PY" -c 'import json, sys; sys.exit(0 if json.load(open(sys.argv[1], encoding="utf-8"))["skip"] else 1)' "$F/pick_state_tau.json"; then
  SKIP_STATE=1
  note "fu_state_tau_large: not run (the best temperature is 1.0 on both sides: the rule would be the control arm)"
else
  run_ev fu_pick_state_tau fu_state_tau_large large --slot-from "$F/pick_state_tau.json"
fi

# 5. survival reflexes (drink, eat, with or without sleep): how much success is lost to dying of neglect.
#    A hand-written controller on the frozen model, used as a diagnosis. The arm is chosen on dev.
#    beta=1000 makes the reflex action certain: the student was never shown SLEEP, drinking or eating,
#    so a mild push would not reliably trigger them.
run_ev "" fu_surv_sleep_dev dev --set slot.rule=survival slot.beta=1000 slot.sleep=true
run_ev "" fu_surv_nosleep_dev dev --set slot.rule=survival slot.beta=1000 slot.sleep=false
after "fu_surv_sleep_dev fu_surv_nosleep_dev" fu_pick_surv \
  "$PY" scripts/pick_setting.py --runs "$F/fu_surv_nosleep_dev" "$F/fu_surv_sleep_dev" --out "$F/pick_surv.json"
run_ev fu_pick_surv fu_surv_large large --slot-from "$F/pick_surv.json"

# 6. comparisons on the same maps
LARGE=()
for s in fu_tau_025_large fu_tau_05_large fu_tau_15_large fu_tau_20_large fu_front_plain_large fu_front_stone_large fu_state_tau_large fu_surv_large; do
  have "$s" && { [ "$s" != fu_state_tau_large ] || [ "$SKIP_STATE" = 0 ]; } && LARGE+=("$F/$s")
done
after fu_ctrl_large fu_deaths "$PY" scripts/death_causes.py --eval "$F/fu_ctrl_large" "${LARGE[@]}" --out "$F/stats/deaths.md"
after "fu_free_dev fu_ctrl_dev" fu_compare_dev "$PY" scripts/compare_runs.py --base "$F/fu_free_dev" --variant "$F/fu_ctrl_dev" --out "$F/stats/free_vs_control_dev.md"
if [ "${#LARGE[@]}" -gt 0 ]; then
  after fu_ctrl_large fu_search "$PY" scripts/search_stats.py --eval "$F/fu_ctrl_large" "${LARGE[@]}" --out "$F/stats/search_after_craft.md"
  after fu_ctrl_large fu_iron "$PY" scripts/iron_stalls.py --dev-maps --eval "$F/fu_ctrl_large" "${LARGE[@]}" --out "$F/stats/iron_stalls.md"
  after fu_ctrl_large fu_compare "$PY" scripts/compare_runs.py --base "$F/fu_ctrl_large" --variant "${LARGE[@]}" --out "$F/stats/compare_large.md"
else
  ALL="$ALL fu_compare"; note "fu_compare: SKIPPED (no finished variant on the large development set)"
fi

[ "$DRY" = 1 ] && { note "dry run: nothing executed"; exit 0; }
missing=0
for s in $ALL; do
  [ -f "$MARK/$s.ok" ] || { note "MISSING: $s"; missing=1; }
done
files=()
for path in "$F" "$R/status.txt" "$LOG"; do
  [ ! -e "$path" ] || files+=("$path")
done
archive="$R/results_followup.tar.gz"
if ! tar --force-local --no-unquote -czf "$archive.tmp" --exclude='*.pt' -- "${files[@]}" || ! mv -f "$archive.tmp" "$archive"; then
  note "FAILED to package $archive"
  exit 1
fi
if [ "$missing" = 1 ]; then
  note "Incomplete; partial results in $archive. Run the same command again to continue."
  exit 1
fi
note "done; copy back $archive ($(du -h "$archive" | cut -f1))"
