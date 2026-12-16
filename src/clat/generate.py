"""Autoregressive response generation with exact bookkeeping for PPO.

Sampling: temperature 1 by default, no top-k/top-p, no logits processors, no constrained
decoding, so the stored log-probability is exactly log pi(response | prompt) under the
model's softmax. Stopping is a deterministic function of the sampled ids:
  * EOS sampled (EOS is part of the response and of its likelihood)
  * accumulated response bytes contain ``</action>`` (no EOS sampled; nothing appended)
  * response byte cap reached (common across architectures, default 1024 bytes)
  * technical token ceiling or context limit
Ids are never truncated or re-tokenised; text after ``</action>`` inside the last token stays."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

STOP_SEQ = b"</action>"


@dataclass
class Generation:
    prompt_ids: list[int]
    response_ids: list[int]
    response_bytes: bytes
    stop_reason: str  # eos | stop_seq | byte_cap | token_cap | context
    logp_sum: float  # sum of log-probs of response ids under the sampling distribution
    token_logps: list[float] = field(default_factory=list)
    value: float | None = None  # V(prompt), read before any response token (batched path)
    n_chunks_prompt: int | None = None  # dynamic-tokenization models only
    n_chunks_total: int | None = None
    slot: dict | None = None  # action-point decoding only (generate_batch_slot): what was scored and chosen

    @property
    def text(self) -> str:
        return self.response_bytes.decode("utf-8", errors="replace")


def prompt_ids(tok, prompt: str) -> list[int]:
    return [tok.bos_id] + tok.encode(prompt) + [tok.sep_id]


@torch.no_grad()
def generate(model, tok, prompt: str | list[int], max_response_bytes: int = 1024,
             max_new_tokens: int = 1024, temperature: float = 1.0, greedy: bool = False,
             generator: torch.Generator | None = None, use_cache: bool = True) -> Generation:
    was_training = model.training
    model.eval()
    p_ids = prompt_ids(tok, prompt) if isinstance(prompt, str) else list(prompt)
    n_ctx = model.lm.cfg.n_ctx if hasattr(model, "lm") else model.cfg.n_ctx
    dev = next(model.parameters()).device
    ids = torch.tensor([p_ids], device=dev)
    out = model(ids, use_cache=use_cache)
    past = out["past"]
    logits = out["logits"][0, -1]
    resp, logps, buf = [], [], b""
    reason = "token_cap"
    for _ in range(max_new_tokens):
        if len(p_ids) + len(resp) >= n_ctx:
            reason = "context"
            break
        lp = torch.log_softmax(logits.float() / (1.0 if greedy else temperature), dim=-1)
        nxt = int(lp.argmax()) if greedy else int(torch.multinomial(lp.exp().cpu(), 1, generator=generator))
        resp.append(nxt)
        logps.append(float(lp[nxt]))
        if nxt == tok.eos_id:
            reason = "eos"
            break
        buf += tok.token_bytes[nxt]
        if STOP_SEQ in buf:
            reason = "stop_seq"
            break
        if len(buf) >= max_response_bytes:
            reason = "byte_cap"
            break
        if use_cache:
            out = model(torch.tensor([[nxt]], device=dev), past=past, use_cache=True)
            past = out["past"]
        else:
            out = model(torch.tensor([p_ids + resp], device=dev))
        logits = out["logits"][0, -1]
    if was_training:
        model.train()
    return Generation(p_ids, resp, buf, reason, float(sum(logps)), logps)


def _sample_rows(lp: torch.Tensor, generators) -> torch.Tensor:
    """Inverse-CDF sampling with one uniform per row from that row's own generator, so an
    episode's samples do not depend on which other episodes share the batch."""
    u = torch.tensor([float(torch.rand(1, generator=g, dtype=torch.float64)) for g in generators],
                     dtype=torch.float64, device=lp.device)
    cdf = lp.double().exp().cumsum(-1)
    idx = torch.searchsorted(cdf, (u * cdf[:, -1])[:, None]).squeeze(-1)
    return idx.clamp_max(lp.shape[-1] - 1)


@torch.no_grad()
def generate_batch(model, tok, prompts: list, max_response_bytes: int = 1024, max_new_tokens: int = 1024,
                   temperature: float = 1.0, greedy: bool = False, generators: list | None = None) -> list[Generation]:
    """Batched generation by full-sequence recomputation (no cache), valid for every
    architecture because all of them are causal and padding-invariant. Rows are right-padded
    contiguous ``prompt + response-so-far`` sequences; finished rows leave the batch.
    If ``model`` has a ``value_head`` the pre-response value is read from the first forward."""
    from .ppo import pad_batch

    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    n_ctx = model.lm.cfg.n_ctx if hasattr(model, "lm") else model.cfg.n_ctx
    P = [prompt_ids(tok, p) if isinstance(p, str) else list(p) for p in prompts]
    n = len(P)
    if not greedy and generators is None:
        raise ValueError("sampling needs one torch.Generator per row")
    resp = [[] for _ in range(n)]
    logps = [[] for _ in range(n)]
    bufs = [b""] * n
    reason = ["token_cap"] * n
    values = [None] * n
    chunks_prompt, chunks_total = [None] * n, [None] * n
    active = [i for i in range(n) if len(P[i]) < n_ctx]
    for i in set(range(n)) - set(active):
        reason[i] = "context"
    step = 0
    while active and step < max_new_tokens:
        ids, attn = pad_batch([P[i] + resp[i] for i in active], tok.pad_id)
        ids, attn = ids.to(dev), attn.to(dev)
        out = model(ids, attn)
        last = attn.sum(-1) - 1
        rows = torch.arange(len(active), device=dev)
        lp = torch.log_softmax(out["logits"][rows, last].float() / (1.0 if greedy else temperature), dim=-1)
        if step == 0:
            if hasattr(model, "value_head"):
                v = model.value_head(out["hidden"][rows, last].float()).squeeze(-1)
                for k, i in enumerate(active):
                    values[i] = float(v[k])
            if "n_chunks" in out["aux"]:
                for k, i in enumerate(active):
                    chunks_prompt[i] = int(out["aux"]["n_chunks"][k])
        if "n_chunks" in out["aux"]:
            for k, i in enumerate(active):
                chunks_total[i] = int(out["aux"]["n_chunks"][k])
        nxt = lp.argmax(-1) if greedy else _sample_rows(lp, [generators[i] for i in active])
        chosen = lp[rows, nxt].tolist()
        still = []
        for k, i in enumerate(active):
            t = int(nxt[k])
            resp[i].append(t)
            logps[i].append(chosen[k])
            if t == tok.eos_id:
                reason[i] = "eos"
                continue
            bufs[i] += tok.token_bytes[t]
            if STOP_SEQ in bufs[i]:
                reason[i] = "stop_seq"
            elif len(bufs[i]) >= max_response_bytes:
                reason[i] = "byte_cap"
            elif len(P[i]) + len(resp[i]) >= n_ctx:
                reason[i] = "context"
            else:
                still.append(i)
        active = still
        step += 1
    if was_training:
        model.train()
    return [Generation(P[i], resp[i], bufs[i], reason[i], float(sum(logps[i])), logps[i], values[i],
                       chunks_prompt[i], chunks_total[i]) for i in range(n)]


@torch.no_grad()
def generate_batch_slot(model, tok, prompts: list, decide, generators: list, max_response_bytes: int = 1024,
                        max_new_tokens: int = 1024, temperature: float = 1.0, keep_slot: bool = False) -> list[Generation]:
    """``generate_batch`` (sampling) with one difference: a row whose response bytes END with
    ``<action>`` pauses; the model's log-probabilities of the 43 action names are computed
    (``slot.score_actions``), ``decide(i, l, feat) -> (tau, bias)`` is asked and the action is drawn
    from exp(l / tau + bias) with the row's own generator; its ids are appended under the usual
    stopping rules. ``feat`` is the hidden state at the last prompt token (observation only).

    Rows that never write ``<action>`` ("not_reached"), whose completing token carries further
    bytes ("unclean") or whose prefix leaves no room for the longest name ("context") are generated
    exactly as ``generate_batch`` would, and are never scored."""
    from .ppo import pad_batch
    from .slot import ACTION_OPEN, action_tails, choose, score_actions

    was_training = model.training
    model.eval()
    dev = next(model.parameters()).device
    n_ctx = model.lm.cfg.n_ctx if hasattr(model, "lm") else model.cfg.n_ctx
    tails = action_tails(tok)
    max_tail = max(len(t) for t in tails)
    P = [prompt_ids(tok, p) if isinstance(p, str) else list(p) for p in prompts]
    n = len(P)
    resp = [[] for _ in range(n)]
    logps = [[] for _ in range(n)]
    bufs = [b""] * n
    reason = ["token_cap"] * n
    status = ["not_reached"] * n
    values, feats = [None] * n, [None] * n
    chunks_prompt, chunks_total = [None] * n, [None] * n
    active = [i for i in range(n) if len(P[i]) < n_ctx]
    for i in set(range(n)) - set(active):
        reason[i] = "context"
    paused, step = [], 0
    while active and step < max_new_tokens:
        ids, attn = pad_batch([P[i] + resp[i] for i in active], tok.pad_id)
        ids, attn = ids.to(dev), attn.to(dev)
        out = model(ids, attn)
        last = attn.sum(-1) - 1
        rows = torch.arange(len(active), device=dev)
        lp = torch.log_softmax(out["logits"][rows, last].float() / temperature, dim=-1)
        if step == 0:
            h = out["hidden"][rows, last].float()
            v = model.value_head(h).squeeze(-1) if hasattr(model, "value_head") else None
            for k, i in enumerate(active):
                feats[i] = h[k].cpu()
                if v is not None:
                    values[i] = float(v[k])
                if "n_chunks" in out["aux"]:
                    chunks_prompt[i] = int(out["aux"]["n_chunks"][k])
        if "n_chunks" in out["aux"]:
            for k, i in enumerate(active):
                chunks_total[i] = int(out["aux"]["n_chunks"][k])
        nxt = _sample_rows(lp, [generators[i] for i in active])
        chosen = lp[rows, nxt].tolist()
        still = []
        for k, i in enumerate(active):
            t = int(nxt[k])
            resp[i].append(t)
            logps[i].append(chosen[k])
            if t == tok.eos_id:
                reason[i] = "eos"
                continue
            bufs[i] += tok.token_bytes[t]
            if STOP_SEQ in bufs[i]:
                reason[i] = "stop_seq"
            elif len(bufs[i]) >= max_response_bytes:
                reason[i] = "byte_cap"
            elif len(P[i]) + len(resp[i]) >= n_ctx:
                reason[i] = "context"
            elif status[i] == "not_reached" and ACTION_OPEN in bufs[i]:
                if not bufs[i].endswith(ACTION_OPEN):
                    status[i] = "unclean"
                    still.append(i)
                elif len(P[i]) + len(resp[i]) + max_tail > n_ctx:
                    status[i] = "context"
                    still.append(i)
                else:
                    status[i] = "scored"
                    paused.append(i)
            else:
                still.append(i)
        active = still
        step += 1
    slots = [{"status": status[i], "chosen": None, "model_top": None, "tau": None, "logp_choice": None,
              "l": None, "feat": None} for i in range(n)]
    if paused:
        L = score_actions(model, tok, [P[i] + resp[i] for i in paused], tails)
        for k, i in enumerate(paused):
            tau, bias = decide(i, L[k], feats[i])
            a, logp = choose(L[k], tau, bias, generators[i])
            slots[i].update(chosen=a, model_top=int(L[k].argmax()), tau=float(tau), logp_choice=float(logp[a]))
            if keep_slot:
                slots[i].update(l=L[k].tolist(), feat=feats[i].tolist())
            logps[i].append(float(logp[a]))  # one entry for the whole name: token_logps is per decision here
            reason[i] = "context"
            for t in tails[a]:  # the same stopping rules as any other response token
                resp[i].append(t)
                bufs[i] += tok.token_bytes[t]
                if STOP_SEQ in bufs[i]:
                    reason[i] = "stop_seq"
                    break
                if len(bufs[i]) >= max_response_bytes:
                    reason[i] = "byte_cap"
                    break
    if was_training:
        model.train()
    out = []
    for i in range(n):
        g = Generation(P[i], resp[i], bufs[i], reason[i], float(sum(logps[i])), logps[i], values[i],
                       chunks_prompt[i], chunks_total[i])
        g.slot = slots[i]
        out.append(g)
    return out
