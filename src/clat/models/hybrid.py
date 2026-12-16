"""One-stage H-Net language models over bytes.

``HybridHNet`` (assignment model "GPT-2 + H-Net", the implementation priority)

    bytes -> embedding -> causal encoder -> official RoutingModule -> official ChunkLayer
          -> GPT-2 blocks on continuous chunk vectors (no BPE, no vocabulary embedding)
          -> official DeChunkLayer (EMA smoothing) -> STE residual path -> causal decoder
          -> byte logits

The forward pass mirrors ``hnet/models/hnet.py::HNet.forward`` step by step and uses the
official RoutingModule / ChunkLayer / DeChunkLayer objects, so the router keeps its official
gradient paths: (a) the boundary probability inside the EMA de-aggregator and (b) the
straight-through ``selected_probs`` factor on the residual path. Boundaries are recomputed on
every forward; nothing about them is cached or detached.

Outer encoder/decoder backends:
    "mamba2"     official ``Isotropic`` stacks of Mamba2 blocks (NVIDIA server only)
    "reference"  a causal GRU stand-in for CPU tests of masking / causality / plumbing.
                 It is a TEST DOUBLE and must never be used for a reported model.

``OfficialHNetLM`` (assignment model "H-Net") wraps the unmodified official
``HNetForCausalLM`` (Mamba2 outer, FlashAttention Transformer inner) with the same interface.

Both run in mask mode with right padding only (no packing), so examples never share
attention, recurrent state or router context."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn

from . import hnet_official
from .gpt2 import Block, GPT2Config


class _STE(torch.autograd.Function):  # identical to hnet/models/hnet.py::STE
    @staticmethod
    def forward(ctx, x):
        return torch.ones_like(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


@dataclass
class HybridConfig:
    vocab_size: int = 260  # 256 bytes + PAD/BOS/EOS/SEP
    d_outer: int = 256
    outer_backend: str = "mamba2"  # "mamba2" | "reference"
    n_enc: int = 2
    n_dec: int = 2
    ssm: dict = field(default_factory=lambda: {"d_conv": 4, "expand": 2, "d_state": 64, "chunk_size": 256})
    # inner GPT-2 on chunk vectors
    d_inner: int = 256
    n_layer: int = 3
    n_head: int = 4
    d_ff: int = 1024
    n_chunk_ctx: int = 2048  # learned chunk-position table (GPT-2 style absolute positions)
    n_ctx: int = 3072  # max bytes (incl. specials) per sequence
    dechunk_headdim: int = 32
    lr_multiplier: list = field(default_factory=lambda: [1.0, 1.0])  # [outer, inner]

    def to_dict(self):
        return asdict(self)


class ReferenceCausalMixer(nn.Module):
    """CPU TEST DOUBLE for the Mamba2 encoder/decoder: a causal GRU stack + LayerNorm."""

    def __init__(self, d_model: int, n_layers: int):
        super().__init__()
        self.rnn = nn.GRU(d_model, d_model, num_layers=n_layers, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.height = n_layers

    def forward(self, x, mask=None):
        return self.norm(x + self.rnn(x)[0])


class Mamba2Mixer(nn.Module):
    """Official ``Isotropic`` stack of ``n`` Mamba2 blocks (arch string "m{n}") in mask mode."""

    def __init__(self, cfg: HybridConfig, n_layers: int, pos_idx: int):
        super().__init__()
        o = hnet_official.official_full()
        layout = [f"m{cfg.n_enc}", ["T1"], f"m{cfg.n_dec}"]
        hcfg = o["HNetConfig"](
            arch_layout=layout, d_model=[cfg.d_outer, cfg.d_inner], d_intermediate=[0, 0],
            vocab_size=cfg.vocab_size, ssm_cfg=o["SSMConfig"](**cfg.ssm),
            attn_cfg=o["AttnConfig"](num_heads=[cfg.n_head, cfg.n_head], rotary_emb_dim=[16, 16],
                                     window_size=[-1, -1]))
        self.iso = o["Isotropic"](config=hcfg, pos_idx=pos_idx, stage_idx=0)
        self.height = self.iso.height
        assert n_layers == len(self.iso.layers)

    def forward(self, x, mask=None):
        return self.iso(x, mask=mask)


class GPT2Inner(nn.Module):
    """GPT-2 blocks over continuous chunk vectors: learned positions, causal attention with a
    valid-chunk key mask, final LayerNorm. No token embedding and no vocabulary head."""

    def __init__(self, cfg: HybridConfig):
        super().__init__()
        bcfg = GPT2Config(vocab_size=1, n_layer=cfg.n_layer, d_model=cfg.d_inner, n_head=cfg.n_head,
                          d_ff=cfg.d_ff, n_ctx=cfg.n_chunk_ctx)
        self.wpe = nn.Embedding(cfg.n_chunk_ctx, cfg.d_inner)
        self.blocks = nn.ModuleList(Block(bcfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_inner)
        self.height = 2 * cfg.n_layer

    def forward(self, x, mask):
        B, M, _ = x.shape
        if M > self.wpe.num_embeddings:
            raise ValueError(f"{M} chunks exceed n_chunk_ctx={self.wpe.num_embeddings}; the router is "
                             "producing far more boundaries than the chunk-position table allows")
        x = x + self.wpe(torch.arange(M, device=x.device))[None]
        causal = torch.ones(M, M, dtype=torch.bool, device=x.device).tril()
        attn = causal[None, None] & mask[:, None, None, :]
        for blk in self.blocks:
            x, _ = blk(x, attn)
        return self.ln_f(x)


class HybridHNet(nn.Module):
    def __init__(self, cfg: HybridConfig):
        super().__init__()
        self.cfg = cfg
        dc = hnet_official.official_dc()
        self.kernel_backend = hnet_official.BACKEND
        D = cfg.d_outer
        if cfg.d_inner < D:
            raise ValueError("d_inner must be >= d_outer (official stages only widen inward)")
        self.embeddings = nn.Embedding(cfg.vocab_size, D)
        if cfg.outer_backend == "mamba2":
            self.encoder = Mamba2Mixer(cfg, cfg.n_enc, pos_idx=0)
            self.decoder = Mamba2Mixer(cfg, cfg.n_dec, pos_idx=2)
        elif cfg.outer_backend == "reference":
            self.encoder = ReferenceCausalMixer(D, cfg.n_enc)
            self.decoder = ReferenceCausalMixer(D, cfg.n_dec)
        else:
            raise ValueError(cfg.outer_backend)
        self.routing_module = dc.RoutingModule(D)
        self.chunk_layer = dc.ChunkLayer()
        # fp32 EMA (official default is bf16) so sequence likelihoods are reproducible for PPO
        self.dechunk_layer = dc.DeChunkLayer(D, dtype=torch.float32, headdim=cfg.dechunk_headdim)
        self.residual_proj = nn.Linear(D, D)
        self.inner = GPT2Inner(cfg)
        # official widening: concatenate a learned pad vector going in, truncate coming out
        self.pad_dimension = nn.Parameter(torch.zeros(cfg.d_inner - D)) if cfg.d_inner > D else None
        self.lm_head = nn.Linear(D, cfg.vocab_size, bias=False)
        self._init_weights()
        self._tag_lr_multipliers()

    # ---- initialisation follows HNetForCausalLM.init_weights / HNet._init_weights -------------
    def _init_weights(self, std: float = 0.02):
        n_res = self.encoder.height + self.decoder.height + self.inner.height
        nn.init.normal_(self.embeddings.weight, std=1.0)
        nn.init.normal_(self.lm_head.weight, std=std)
        for mixer in (self.encoder, self.decoder):
            for name, m in mixer.named_modules():
                if isinstance(m, nn.Linear) and not getattr(m.weight, "_no_reinit", False):
                    scaled = "out_proj" in name or "fc2" in name
                    nn.init.normal_(m.weight, std=std / math.sqrt(n_res) if scaled else std)
        for m in self.inner.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=std)
                nn.init.zeros_(m.bias)
        nn.init.normal_(self.inner.wpe.weight, std=std)
        for b in self.inner.blocks:
            for w in (b.proj.weight, b.fc_out.weight):
                nn.init.normal_(w, std=std / math.sqrt(n_res))
        nn.init.zeros_(self.residual_proj.weight)  # official: residual starts as bias only
        nn.init.zeros_(self.residual_proj.bias)
        # routing q/k projections keep the official identity initialisation

    def _tag_lr_multipliers(self):
        outer, inner = self.cfg.lr_multiplier
        inner_ids = {id(p) for p in self.inner.parameters()}
        if self.pad_dimension is not None:
            inner_ids.add(id(self.pad_dimension))
        for p in self.parameters():
            p._optim = {"lr_multiplier": inner if id(p) in inner_ids else outer}

    @property
    def d_model(self):
        return self.cfg.d_outer

    def forward(self, ids, attn_mask=None, past=None, use_cache=False):
        if past is not None or use_cache:
            raise NotImplementedError("HybridHNet has no incremental cache; use full-sequence forwards")
        B, L = ids.shape
        if L > self.cfg.n_ctx:
            raise ValueError(f"sequence length {L} exceeds n_ctx {self.cfg.n_ctx}")
        mask = torch.ones(B, L, dtype=torch.bool, device=ids.device) if attn_mask is None else attn_mask.bool()
        x = self.encoder(self.embeddings(ids), mask=mask)
        residual = self.residual_proj(x.float())
        bp = self.routing_module(x, mask=mask)
        chunks, _, _, chunk_mask = self.chunk_layer(x, bp.boundary_mask, mask=mask)
        if self.pad_dimension is not None:
            chunks = torch.cat((chunks, self.pad_dimension.expand(chunks.shape[:-1] + (-1,))), dim=-1)
        z = self.inner(chunks, chunk_mask)[..., : self.cfg.d_outer]
        y = self.dechunk_layer(z, bp.boundary_mask, bp.boundary_prob, mask=mask)
        y = y.float() * _STE.apply(bp.selected_probs) + residual
        h = self.decoder(y, mask=mask)
        aux = {"router": [(bp.boundary_mask, bp.boundary_prob[..., -1])],
               "n_chunks": bp.boundary_mask.sum(-1), "n_valid": mask.sum(-1)}
        return {"logits": self.lm_head(h), "hidden": h, "past": None, "aux": aux}

    def param_report(self) -> dict:
        n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
        rep = {"total": n(self), "embeddings": n(self.embeddings), "lm_head": n(self.lm_head),
               "encoder": n(self.encoder), "decoder": n(self.decoder), "router": n(self.routing_module),
               "residual_proj": n(self.residual_proj), "inner_gpt2_blocks": n(self.inner.blocks),
               "inner_positions": n(self.inner.wpe), "inner_final_ln": n(self.inner.ln_f),
               "pad_dimension": 0 if self.pad_dimension is None else self.pad_dimension.numel(),
               "dechunk": n(self.dechunk_layer)}
        assert rep["total"] == sum(v for k, v in rep.items() if k != "total")
        return rep


class OfficialHNetLM(nn.Module):
    """The unmodified official ``HNetForCausalLM`` (one stage, Mamba2 outer + Transformer inner).

    FlashAttention accepts only fp16/bf16, so the forward runs under bf16 autocast with fp32
    master weights (the official DeChunkLayer also uses bf16). Logits and hidden states are
    returned in fp32. ``cfg``: {"arch_layout", "d_model", "d_intermediate", "vocab_size",
    "ssm_cfg", "attn_cfg", "tie_embeddings", "lr_multiplier", "n_ctx"}."""

    def __init__(self, cfg: dict):
        super().__init__()
        o = hnet_official.official_full()
        self.cfg_dict = dict(cfg)
        hcfg = o["HNetConfig"](
            arch_layout=cfg["arch_layout"], d_model=cfg["d_model"], d_intermediate=cfg["d_intermediate"],
            vocab_size=cfg["vocab_size"], ssm_cfg=o["SSMConfig"](**cfg["ssm_cfg"]),
            attn_cfg=o["AttnConfig"](**cfg["attn_cfg"]), tie_embeddings=cfg.get("tie_embeddings", False))
        self.model = o["HNetForCausalLM"](hcfg)
        self.model.init_weights()
        self.model.apply_lr_multiplier(cfg.get("lr_multiplier", [1.0, 1.0]))
        self.n_ctx = cfg.get("n_ctx", 3072)
        self.kernel_backend = hnet_official.BACKEND

    class _Cfg:
        def __init__(self, d, n_ctx):
            self._d, self.n_ctx = d, n_ctx

        def to_dict(self):
            return dict(self._d)

    @property
    def cfg(self):
        return OfficialHNetLM._Cfg(self.cfg_dict, self.n_ctx)

    @property
    def d_model(self):
        return self.cfg_dict["d_model"][0]

    def forward(self, ids, attn_mask=None, past=None, use_cache=False):
        if past is not None or use_cache:
            raise NotImplementedError("use full-sequence forwards")
        mask = torch.ones_like(ids, dtype=torch.bool) if attn_mask is None else attn_mask.bool()
        with torch.autocast(device_type=ids.device.type, dtype=torch.bfloat16):
            h, bpred = self.model.backbone(self.model.embeddings(ids), mask=mask)
            logits = self.model.lm_head(h)
        bp = bpred[0]
        aux = {"router": [(b.boundary_mask, b.boundary_prob[..., -1].float()) for b in bpred[:1]],
               "n_chunks": bp.boundary_mask.sum(-1), "n_valid": mask.sum(-1)}
        return {"logits": logits.float(), "hidden": h.float(), "past": None, "aux": aux}

    def param_report(self) -> dict:
        n = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
        b = self.model.backbone
        return {"total": n(self), "embeddings": n(self.model.embeddings), "lm_head": n(self.model.lm_head),
                "encoder": n(b.encoder), "decoder": n(b.decoder), "router": n(b.routing_module),
                "residual_proj": n(b.residual_proj), "inner_transformer": n(b.main_network),
                "dechunk": n(b.dechunk_layer)}
