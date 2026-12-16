#!/usr/bin/env bash
# Three frozen iron variants. Reuse the original GPT-2 control by default.
set -euo pipefail
cd "$(dirname "$0")"
BASE="${BASE:-$PWD}"
CKPT="${CKPT:-$BASE/final_v4/runs/final/pretrain/gpt2_s0/best.pt}"
CONTROL="${CONTROL:-$BASE/ppo_v2/runs/final/followup/fu_ctrl_large}"
LOCK="${LOCK:-$BASE/final_v4/runs/final/.pid}"
PY="${PY:-$BASE/.venv/bin/python}"
R="${R:-runs/iron_followup}"
DRY="${DRY:-0}"
RUN_CONTROL="${RUN_CONTROL:-0}"
if [ "$RUN_CONTROL" = 1 ]; then
    CONTROL="$R/control"
fi
export CLAT_STUDENT_PROMPT=student-v3 PYTHONUNBUFFERED=1

if [ "$DRY" != 1 ]; then
    [ -s "$CKPT" ] || {
        echo "Missing checkpoint: $CKPT" >&2
        exit 1
    }
    if [ "$RUN_CONTROL" != 1 ] && { [ ! -s "$CONTROL/summary.json" ] || [ ! -s "$CONTROL/episodes.jsonl" ]; }; then
        echo "Missing completed 43-action control: $CONTROL" >&2
        exit 1
    fi
    if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK")" 2>/dev/null; then
        echo "Another project run owns the GPU (pid $(cat "$LOCK"))." >&2
        exit 1
    fi
    echo "$$" > "$LOCK"
    trap '[ "$(cat "$LOCK" 2>/dev/null)" = "$$" ] && rm -f "$LOCK"' EXIT
    mkdir -p "$R/logs" "$R/.stages"
fi

stage() {
    local name="$1"
    shift
    if [ "$DRY" = 1 ]; then
        printf 'DRY %s:' "$name"
        printf ' %q' "$@"
        printf '\n'
    elif [ -f "$R/.stages/$name.ok" ]; then
        echo "[$(date '+%T')] $name: already done" | tee -a "$R/status.txt"
    else
        echo "[$(date '+%T')] $name: starting" | tee -a "$R/status.txt"
        if "$@" > "$R/logs/$name.log" 2>&1; then
            touch "$R/.stages/$name.ok"
            echo "[$(date '+%T')] $name: OK" | tee -a "$R/status.txt"
        else
            echo "[$(date '+%T')] $name: FAILED (see $R/logs/$name.log)" | tee -a "$R/status.txt"
            return 1
        fi
    fi
}

rules=(iron_subgoal iron_subgoal_search)
if [ "$RUN_CONTROL" = 1 ]; then
    rules=(control "${rules[@]}")
fi
for rule in "${rules[@]}"; do
    stage "$rule" "$PY" scripts/evaluate.py --ckpt "$CKPT" --config configs/eval_dev_large.json \
        --goal collect_iron --out "$R/$rule" --set "slot.rule=$rule" device=cuda
done
stage funnel env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu "$PY" scripts/iron_funnel.py \
    --control "$CONTROL" --subgoal "$R/iron_subgoal" --search "$R/iron_subgoal_search" \
    --out "$R/funnel.md"

[ "$DRY" = 1 ] && exit 0
cat "$R/funnel.md"
tar --force-local -czf "$R/results_iron_followup.tar.gz.tmp" -C "$R" \
    "${rules[@]}" funnel.md funnel.json logs status.txt
mv -f "$R/results_iron_followup.tar.gz.tmp" "$R/results_iron_followup.tar.gz"
echo "Copy back $R/results_iron_followup.tar.gz"
