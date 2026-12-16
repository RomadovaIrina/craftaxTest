"""Small GPT-2-style decoder, randomly initialised (no pretrained weights).

Interface shared by every student architecture (GPT-2, H-Net, hybrid):
    forward(ids [B,T], attn_mask [B,T] bool, past=None, use_cache=False)
        -> {"logits": [B,T,V], "hidden": [B,T,D], "past": ..., "aux": {}}
``hidden`` is the final-layer state used by the PPO value head. Right padding only; there is
no sequence packing, so examples never share attention."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPT2Config:
    vocab_size: int = 4096
    n_layer: int = 4
    d_model: int = 256
    n_head: int = 4
    d_ff: int = 1024
    n_ctx: int = 2048
    dropout: float = 0.0  # kept 0: rollout and update distributions must match

    def to_dict(self):
        return asdict(self)


class Block(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()
        self.n_head = cfg.n_head
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.fc = nn.Linear(cfg.d_model, cfg.d_ff)
        self.fc_out = nn.Linear(cfg.d_ff, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, mask, past=None):
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.n_head, D // self.n_head).transpose(1, 2) for t in (q, k, v))
        if past is not None:
            k = torch.cat([past[0], k], dim=2)
            v = torch.cat([past[1], v], dim=2)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, D)))
        x = x + self.drop(self.fc_out(F.gelu(self.fc(self.ln2(x)), approximate="tanh")))
        return x, (k, v)


class GPT2(nn.Module):
    def __init__(self, cfg: GPT2Config):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.wpe = nn.Embedding(cfg.n_ctx, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.apply(self._init)
        for b in self.blocks:  # GPT-2 residual-projection scaling
            for w in (b.proj.weight, b.fc_out.weight):
                nn.init.normal_(w, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    @property
    def d_model(self):
        return self.cfg.d_model

    def forward(self, ids, attn_mask=None, past=None, use_cache=False):
        B, T = ids.shape
        P = 0 if past is None else past[0][0].shape[2]
        if P + T > self.cfg.n_ctx:
            raise ValueError(f"sequence length {P + T} exceeds n_ctx {self.cfg.n_ctx}")
        pos = torch.arange(P, P + T, device=ids.device)
        x = self.wte(ids) + self.wpe(pos)[None]
        # boolean mask [B,1,T,P+T]: causal AND key is a real (non-pad) token
        causal = torch.ones(T, P + T, dtype=torch.bool, device=ids.device).tril(diagonal=P)
        mask = causal[None, None].expand(B, 1, T, P + T)
        if attn_mask is not None:
            if past is not None and attn_mask.shape[1] != P + T:
                raise ValueError("with a cache, attn_mask must cover past + new tokens")
            mask = mask & attn_mask[:, None, None, -(P + T):].bool()
        new_past = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, mask, None if past is None else past[i])
            new_past.append(kv)
        h = self.ln_f(x)
        logits = h @ self.wte.weight.T  # tied input/output embeddings
        return {"logits": logits, "hidden": h, "past": new_past if use_cache else None, "aux": {}}

    def param_report(self) -> dict:
        emb = self.wte.weight.numel()
        pos = self.wpe.weight.numel()
        blocks = sum(p.numel() for p in self.blocks.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {"total": total, "token_embedding(tied)": emb, "position_embedding": pos,
                "blocks": blocks, "final_ln": sum(p.numel() for p in self.ln_f.parameters())}


def make_value_head(d_model: int, hidden: int = 0, seed: int = 0) -> nn.Module:
    """Critic head. ``hidden`` = 0: one linear layer (the first PPO runs). ``hidden`` > 0: linear, tanh,
    linear. Either way the output layer starts near zero, so a fresh critic predicts about 0."""
    g = torch.Generator().manual_seed(seed)
    if hidden <= 0:
        head = nn.Linear(d_model, 1)
        with torch.no_grad():
            head.weight.normal_(0.0, 0.01, generator=g)
            head.bias.zero_()
        return head
    head = nn.Sequential(nn.Linear(d_model, hidden), nn.Tanh(), nn.Linear(hidden, 1))
    with torch.no_grad():
        head[0].weight.normal_(0.0, 1.0 / math.sqrt(d_model), generator=g)
        head[0].bias.zero_()
        head[2].weight.normal_(0.0, 0.01, generator=g)
        head[2].bias.zero_()
    return head


def value_head_from_state(d_model: int, state: dict) -> nn.Module:
    """Rebuild the critic head a checkpoint stores (its shape is read from the stored tensors)."""
    head = make_value_head(d_model, state["0.weight"].shape[0] if "0.weight" in state else 0)
    head.load_state_dict(state)
    return head


class ActorCritic(nn.Module):
    """Language policy + scalar value head on the hidden state of the last PROMPT token
    (the separator), i.e. before any response token is generated."""

    def __init__(self, lm: nn.Module, value_init_seed: int = 0, value_hidden: int = 0):
        super().__init__()
        self.lm = lm
        self.value_head = make_value_head(lm.d_model, value_hidden, value_init_seed)

    def forward(self, *a, **kw):
        return self.lm(*a, **kw)
