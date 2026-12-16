#!/usr/bin/env bash
# Queue frozen-policy iron evaluations after the H-Net/R3 training queue.
set -euo pipefail
cd "$(dirname "$0")"
BASE="${BASE:-$PWD}"
FINAL="$BASE/final_v4/runs/final"
COMPLETION="${COMPLETION:-$BASE/completion_2026-12-10/runs/completion}"
R="${R:-runs/iron_comparison}"
PY="${PY:-$BASE/.venv/bin/python}"
DRY="${DRY:-0}"
LOCK="$FINAL/.pid"
export CLAT_STUDENT_PROMPT=student-v3 PYTHONUNBUFFERED=1

note() { printf '[%s] %s\n' "$(date '+%T')" "$*" | tee -a "$R/status.txt"; }

gpu_queue_active() {
    [ -r "$LOCK" ] && read -r owner 2>/dev/null <"$LOCK" && kill -0 "$owner" 2>/dev/null
}

if [ "$DRY" != 1 ]; then
    mkdir -p "$R"
    exec 9>"$R/queue.lock"
    flock -n 9 || { echo "This iron comparison is already queued." >&2; exit 1; }
    if gpu_queue_active; then
        note "Waiting for GPU queue (pid $owner)."
        while gpu_queue_active; do
            sleep 20
        done
    fi
fi

run_model() {
    local name="$1" ckpt="$2" marker="$3"
    if [ "$DRY" != 1 ]; then
        if [ ! -s "$ckpt" ] || { [ -n "$marker" ] && [ ! -f "$marker" ]; }; then
            note "$name: no completed training checkpoint at $ckpt"
            return 1
        fi
        note "$name: starting $ckpt"
    fi
    if ! env BASE="$BASE" LOCK="$LOCK" PY="$PY" CKPT="$ckpt" R="$R/$name" DRY="$DRY" RUN_CONTROL=1 \
        bash run_iron_followup.sh; then
        note "$name: FAILED. See $R/$name/logs and the launcher output."
        return 1
    fi
    if [ "$DRY" != 1 ]; then
        note "$name: OK"
    fi
}

failed=0
run_model hnet_sft "$COMPLETION/pretrain/hnet_s0/best.pt" "$COMPLETION/.stages/pretrain_hnet.ok" || failed=1
run_model hybrid_sft "$FINAL/pretrain/hybrid_s0/best.pt" "" || failed=1
run_model hybrid_r1 "$FINAL/ppo/r1_hybrid_ppo_s0/last.pt" "" || failed=1
run_model hybrid_r3 "$COMPLETION/ppo/r3_hybrid_ppo_ratio_s0/last.pt" "$COMPLETION/.stages/ppo_r3.ok" || failed=1

[ "$DRY" = 1 ] && exit "$failed"

files=(status.txt)
for name in hnet_sft hybrid_sft hybrid_r1 hybrid_r3; do
    [ ! -d "$R/$name" ] || files+=("$name")
done
tar --force-local -czf "$R/results_iron_comparison.tar.gz.tmp" --exclude='results_iron_followup.tar.gz' \
    -C "$R" "${files[@]}"
mv -f "$R/results_iron_comparison.tar.gz.tmp" "$R/results_iron_comparison.tar.gz"
if [ "$failed" = 0 ]; then
    note "Done. Copy $R/results_iron_comparison.tar.gz."
else
    note "Incomplete. Copy $R/results_iron_comparison.tar.gz for results and logs."
fi
exit "$failed"
