"""Student architectures, all randomly initialised.

    gpt2    fixed BPE tokens, GPT-2 decoder                         (CPU or GPU)
    hybrid  bytes, official H-Net outer mechanism + GPT-2 inner     (Mamba2 outer: GPU only)
    hnet    bytes, unmodified official HNetForCausalLM              (GPU only)

Shared forward interface: ``model(ids, attn_mask) -> {"logits", "hidden", "past", "aux"}``."""
from .gpt2 import GPT2, ActorCritic, GPT2Config

ARCH_TOKENIZER = {"gpt2": "bpe", "hybrid": "bytes", "hnet": "bytes"}


def build_model(arch: str, cfg: dict):
    if arch == "gpt2":
        return GPT2(GPT2Config(**cfg))
    if arch == "hybrid":
        from .hybrid import HybridConfig, HybridHNet
        return HybridHNet(HybridConfig(**cfg))
    if arch == "hnet":
        from .hybrid import OfficialHNetLM
        return OfficialHNetLM(cfg)
    raise ValueError(arch)


def model_n_ctx(model) -> int:
    lm = model.lm if hasattr(model, "lm") else model
    return lm.cfg.n_ctx


__all__ = ["GPT2", "GPT2Config", "ActorCritic", "build_model", "model_n_ctx", "ARCH_TOKENIZER"]
