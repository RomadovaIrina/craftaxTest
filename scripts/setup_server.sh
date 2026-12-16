#!/usr/bin/env bash
# Set up the NVIDIA Linux training server. Run from the repository root:
#
#   bash scripts/setup_server.sh              # default: PyTorch 2.6.0 + CUDA 12.6 wheels
#
# Nothing here is assumed to work on a given machine: the script stops at the first failure,
# and scripts/preflight_gpu.py then verifies the kernels with real forward/backward passes.
# JAX is installed CPU-only on purpose: Craftax steps take ~3 ms on CPU and this keeps JAX
# from pre-allocating GPU memory next to PyTorch.
set -euo pipefail

PY_VERSION="${PY_VERSION:-3.11}"
TORCH_VERSION="${TORCH_VERSION:-2.6.0}"
TORCH_CUDA="${TORCH_CUDA:-cu126}"
CRAFTAX_COMMIT=d8499d3da008f21c8b67404aae72551c9b1d636a
HNET_COMMIT=3673fe1217ebeb0d1438c7c71d58d32bdd190ec2
BALROG_COMMIT=b7afe79e3e4265811cfa985ed7c95c4d1a11e3f5

echo "== system =="; uname -a; nvidia-smi; df -h . | tail -1
command -v nvcc >/dev/null && nvcc --version | tail -1 || echo "nvcc not found (needed only if wheels must be compiled)"
command -v uv >/dev/null || { echo "installing uv"; curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }

clone_at() {  # url dir commit
  [ -d "$2/.git" ] || git clone -q "$1" "$2"
  git -C "$2" fetch -q origin "$3" 2>/dev/null || true
  git -C "$2" checkout -q "$3"
  echo "$2 @ $(git -C "$2" rev-parse HEAD)"
}
mkdir -p third_party
clone_at https://github.com/MichaelTMatthews/Craftax third_party/craftax "$CRAFTAX_COMMIT"
clone_at https://github.com/goombalab/hnet third_party/hnet "$HNET_COMMIT"
clone_at https://github.com/balrog-ai/BALROG third_party/balrog "$BALROG_COMMIT"

[ -d .venv ] || uv venv --python "$PY_VERSION" .venv
PIP="uv pip install --python .venv"
echo "== torch $TORCH_VERSION ($TORCH_CUDA) =="
$PIP "torch==$TORCH_VERSION+$TORCH_CUDA" --index-url "https://download.pytorch.org/whl/$TORCH_CUDA"
echo "== Craftax (CPU JAX) =="
$PIP -e third_party/craftax
echo "== project deps =="
$PIP tokenizers einops optree pytest matplotlib nbformat nbclient ipykernel jupyter_client huggingface_hub
echo "== official H-Net stack: mamba_ssm, causal_conv1d, flash_attn, triton (may compile; needs CUDA toolkit) =="
$PIP setuptools wheel packaging ninja
# hnet's pyproject pins mamba_ssm / causal_conv1d by commit and flash_attn==2.8.0.post2.
# --no-build-isolation lets those builds see the torch installed above.
# Constrain resolution to the installed CUDA build so H-Net's Triton dependency
# cannot replace torch after the CUDA extensions have already been built.
TORCH_BUILD=$(.venv/bin/python -c 'from importlib.metadata import version; print(version("torch"))')
# The pinned Mamba generation helper still imports the Transformers 4.x aliases.
printf 'torch==%s\ntransformers==4.51.3\n' "$TORCH_BUILD" > .venv/clat-hnet-constraints.txt
# Use the release wheel matching the PyTorch ABI for the default Linux build.
# The source distribution can install a wheel with mismatched C++ symbols.
if [[ "$TORCH_BUILD" == '2.6.0+cu126' && "$PY_VERSION" == '3.11' && "$(uname -m)" == 'x86_64' ]]; then
  FLASH_ABI=$(.venv/bin/python -c 'import torch; print(str(torch.compiled_with_cxx11_abi()).upper())')
  FLASH_WHEEL="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.0.post2/flash_attn-2.8.0.post2%2Bcu12torch2.6cxx11abi${FLASH_ABI}-cp311-cp311-linux_x86_64.whl"
  $PIP --no-deps "$FLASH_WHEEL"
fi
$PIP --no-build-isolation --no-cache -c .venv/clat-hnet-constraints.txt -e third_party/hnet || {
  echo "!! official H-Net stack failed to install. Record the error above in docs/server_preflight.md."
  echo "!! The GPT-2 baseline still works; the H-Net and hybrid models do not. Do not substitute a simplified model silently."
  exit 1
}
uv pip freeze --python .venv > requirements-lock.server.txt
echo "== done. Next: .venv/bin/python scripts/preflight_gpu.py =="
