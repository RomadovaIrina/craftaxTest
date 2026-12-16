"""Action-point decoding for the follow-up experiments.

The model writes its response as usual. When the response bytes end with ``<action>`` generation
pauses, the model's own log-probability of every Craftax action name (followed by ``</action>``)
is computed, and a rule chooses among the 43:

    pi(a | s)  proportional to  exp( l(s, a) / tau  +  bias(a) )

``l`` is taken at temperature 1 and normalised over the 43 names. The chosen name's ids are appended
as ordinary response ids. A response that never reaches ``<action>`` is not touched."""
from __future__ import annotations

import torch

from .env import ACTION_NAMES

ACTION_OPEN = b"<action>"
ACTION_CLOSE = "</action>"


def action_tails(tok) -> list[list[int]]:
    """Token ids of ``NAME</action>`` for every action, in ``ACTION_NAMES`` order. Raises if the
    tokenizer does not split ``<action>NAME</action>`` exactly after ``<action>`` (then a name scored
    on its own would not be the sequence the model was trained on)."""
    lead = tok.encode("<action>")
    tails = []
    for name in ACTION_NAMES:
        tail = tok.encode(name + ACTION_CLOSE)
        if tok.encode("<action>" + name + ACTION_CLOSE) != lead + tail:
            raise ValueError(f"tokenizer merges across '<action>|{name}': action names cannot be scored separately")
        tails.append(tail)
    return tails


@torch.no_grad()
def score_actions(model, tok, prefixes: list[list[int]], tails: list[list[int]], batch: int = 256) -> torch.Tensor:
    """log p(tail_a | prefix) for every prefix and action, log-softmax-normalised over actions: [B, A].
    One teacher-forced pass over ``prefix + tail`` (no cache: valid for every architecture)."""
    from .ppo import pad_batch

    dev = next(model.parameters()).device
    seqs = [(p, t) for p in prefixes for t in tails]
    out = []
    for i in range(0, len(seqs), batch):
        part = seqs[i:i + batch]
        ids, attn = pad_batch([p + t for p, t in part], tok.pad_id)
        ids, attn = ids.to(dev), attn.to(dev)
        logp = torch.log_softmax(model(ids, attn)["logits"][:, :-1].float(), dim=-1)
        tok_lp = logp.gather(-1, ids[:, 1:, None]).squeeze(-1)
        for k, (p, t) in enumerate(part):
            out.append(tok_lp[k, len(p) - 1:len(p) - 1 + len(t)].sum())
    raw = torch.stack(out).view(len(prefixes), len(tails))
    return torch.log_softmax(raw, dim=-1).cpu()


def choose(l: torch.Tensor, tau: float, bias: torch.Tensor, generator: torch.Generator) -> tuple[int, torch.Tensor]:
    """Draw one action from exp(l / tau + bias) with one uniform from ``generator`` (inverse CDF, as
    ``generate._sample_rows``). Returns the index and the log-probabilities it was drawn from."""
    if tau <= 0:
        raise ValueError(f"tau must be positive, got {tau}")
    logp = torch.log_softmax(l.double() / float(tau) + bias.double(), dim=-1)
    u = float(torch.rand(1, generator=generator, dtype=torch.float64))
    cdf = logp.exp().cumsum(-1)
    idx = int(torch.searchsorted(cdf, torch.tensor(u * float(cdf[-1]), dtype=torch.float64),
                                 right=True).clamp_max(len(l) - 1))
    return idx, logp.float()
