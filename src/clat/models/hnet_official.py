"""Access to the official H-Net code (goombalab/hnet @ 3673fe1) from ``third_party/hnet``.

On the NVIDIA server (mamba_ssm, flash_attn, causal_conv1d, triton installed) the official
package is imported unchanged: ``BACKEND == "official"``.

On a machine without those kernels (CPU development), ``hnet/modules/dc.py`` — the official
RoutingModule, ChunkLayer and DeChunkLayer source — is still loaded UNCHANGED from the pinned
clone; only the Mamba2 SSD Triton kernel it calls for the EMA de-aggregator is replaced by
``ssd_scan_reference`` below (same recurrence, plain PyTorch). ``BACKEND == "cpu-reference"``.
The GPU preflight compares the reference kernel against the real one."""
from __future__ import annotations

import importlib
import importlib.util
import sys
import types
from pathlib import Path

import torch

HNET_ROOT = Path(__file__).resolve().parents[3] / "third_party" / "hnet"
HNET_COMMIT = "3673fe1217ebeb0d1438c7c71d58d32bdd190ec2"
BACKEND: str | None = None
IMPORT_ERROR: str | None = None  # why the official package could not be imported (kept, never hidden)
_dc = None


def ssd_scan_reference(x, dt, A, B, C, chunk_size=None, seq_idx=None, **_):
    """Reference for ``mamba_chunk_scan_combined`` restricted to d_state = 1 (the only form the
    DeChunkLayer uses):  h_t = exp(A*dt_t) * h_{t-1} + dt_t * B_t * x_t ;  y_t = C_t * h_t.
    x: (b, l, h, p)  dt: (b, l, h)  A: (h,)  B, C: (b, l, 1, 1)."""
    if seq_idx is not None:
        raise NotImplementedError("reference kernel supports mask mode only (no packed sequences)")
    if B.shape[-1] != 1 or C.shape[-1] != 1 or B.shape[-2] != 1:
        raise NotImplementedError("reference kernel supports d_state = 1, one group")
    decay = torch.exp(A.to(dt.dtype)[None, None, :] * dt)  # (b, l, h)
    inp = (dt * B[..., 0, 0][..., None])[..., None] * x  # (b, l, h, p)
    h = torch.zeros_like(x[:, 0])
    ys = []
    for t in range(x.shape[1]):
        h = decay[:, t, :, None] * h + inp[:, t]
        ys.append(h * C[:, t, 0, 0][:, None, None])
    return torch.stack(ys, dim=1)


def _load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def official_dc():
    """Return the official ``hnet.modules.dc`` module (RoutingModule, ChunkLayer, DeChunkLayer)."""
    global BACKEND, IMPORT_ERROR, _dc
    if _dc is not None:
        return _dc
    if not (HNET_ROOT / "hnet" / "modules" / "dc.py").exists():
        raise FileNotFoundError(f"pinned H-Net clone not found at {HNET_ROOT} (see README setup)")
    if str(HNET_ROOT) not in sys.path:
        sys.path.insert(0, str(HNET_ROOT))
    try:
        _dc = importlib.import_module("hnet.modules.dc")
        BACKEND = "official"
        return _dc
    except ImportError:
        import traceback
        IMPORT_ERROR = traceback.format_exc()
        for k in [k for k in sys.modules if k == "hnet" or k.startswith("hnet.")]:
            del sys.modules[k]  # drop the half-imported package
    # CPU path: stub ONLY the Triton kernel module, then exec the official source files.
    for name in ("mamba_ssm", "mamba_ssm.ops", "mamba_ssm.ops.triton"):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = []
            m.__clat_stub__ = True
            sys.modules[name] = m
    kern = types.ModuleType("mamba_ssm.ops.triton.ssd_combined")
    kern.mamba_chunk_scan_combined = ssd_scan_reference
    kern.__clat_stub__ = True
    sys.modules["mamba_ssm.ops.triton.ssd_combined"] = kern
    for name, sub in (("hnet", "hnet"), ("hnet.modules", "hnet/modules")):
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(HNET_ROOT / sub)]
        pkg.__clat_stub__ = True
        sys.modules[name] = pkg
    _load_by_path("hnet.modules.utils", HNET_ROOT / "hnet" / "modules" / "utils.py")
    _dc = _load_by_path("hnet.modules.dc", HNET_ROOT / "hnet" / "modules" / "dc.py")
    BACKEND = "cpu-reference"
    return _dc


def official_full():
    """Import the complete official package (GPU server only). Returns the ``hnet`` module tree
    pieces needed by the adapters; raises ImportError with a clear message otherwise."""
    official_dc()
    if BACKEND != "official":
        raise ImportError("the official H-Net stack (mamba_ssm, flash_attn, causal_conv1d, triton) is not "
                          "installed or failed to import; Mamba2 / FlashAttention models can only be built on the "
                          f"NVIDIA server.\nOriginal import error:\n{IMPORT_ERROR}")
    from hnet.models.config_hnet import AttnConfig, HNetConfig, SSMConfig
    from hnet.models.mixer_seq import HNetForCausalLM
    from hnet.modules.isotropic import Isotropic
    return {"HNetConfig": HNetConfig, "SSMConfig": SSMConfig, "AttnConfig": AttnConfig,
            "HNetForCausalLM": HNetForCausalLM, "Isotropic": Isotropic}
