#!/usr/bin/env bash
# Full training and final-map evaluation. Start from the restored teacher store.
set -euo pipefail
cd "$(dirname "$0")/.."
export CLAT_STUDENT_PROMPT=student-v3 JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
py=.venv/bin/python
base=runs/reproduce
test -x "$py"
test -d data/teacher/dataset/episodes
evaluate_policy() {
    "$py" scripts/evaluate.py --config configs/eval_final.json --ckpt "$1" --out "$base/eval/$2"
}
for arch in gpt2 hybrid hnet; do
    "$py" scripts/pretrain.py --config "configs/submission/$arch.json"
    evaluate_policy "$base/pretrain/${arch}_s0/best.pt" "${arch}_sft"
done
"$py" scripts/train_ppo.py --config configs/submission/r1.json
evaluate_policy "$base/ppo/r1_hybrid_ppo_s0/last.pt" r1_last
"$py" scripts/train_ppo.py --config configs/submission/r2.json
evaluate_policy "$base/ppo/r2_gpt2_ppo_s0/last.pt" r2_last
evaluate_policy "$base/ppo/r2_gpt2_ppo_s0/best.pt" r2_best
TRITON_F32_DEFAULT=ieee NVIDIA_TF32_OVERRIDE=0 TRITON_CACHE_DIR="$PWD/$base/triton_ieee" \
    "$py" scripts/train_ppo.py --config configs/submission/r3.json
evaluate_policy "$base/ppo/r3_hybrid_ppo_ratio_s0/last.pt" r3_last
