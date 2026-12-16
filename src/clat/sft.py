"""Supervised pretraining on teacher demonstrations (shared by all architectures).

Example: [BOS] prompt [SEP] original_teacher_response [EOS]. Cross-entropy covers only the
response tokens and EOS (tags, reasoning and action included); prompt and padding are
excluded. Right padding, no packing. Dynamic models add ``alpha * L_ratio`` computed over all
valid positions (prompt + response + specials, mandatory first boundary included).

    BPB = total response NLL (incl. EOS) / (ln 2 * total response UTF-8 bytes)

Fair budgets: the example order is a pure function of (seed, epoch) and independent of the
architecture, so update k of every model has consumed exactly the same raw examples and raw
bytes. Checkpoints are written at shared raw-byte milestones, plus ``last`` and ``best``."""
from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .generate import prompt_ids
from .prompts import parse_response
from .tokenization import load_tokenizer, tokenizer_spec


# --------------------------------------------------------------------------- examples

@dataclass
class Example:
    prompt: str
    response: str
    episode_id: str
    step_id: int

    @property
    def n_bytes(self) -> int:  # raw UTF-8 bytes of prompt + response (specials not counted)
        return len(self.prompt.encode("utf-8")) + len(self.response.encode("utf-8"))


def examples_from_episodes(episodes, max_example_bytes: int | None = None):
    """Filter teacher steps into supervised examples. The filter is architecture-independent
    (byte lengths, parse status) and every removal is counted by reason. Teacher mistakes are
    kept as they are: only malformed responses and target/executed mismatches are removed."""
    kept, removed = [], Counter()
    for ep in episodes:
        for s in ep["steps"]:
            if s["parse_status"] != "ok":
                removed[f"parse:{s['parse_status']}"] += 1
                continue
            p = parse_response(s["raw_response"])
            if s["executed_action"] != p.action_id:
                removed["executed_differs_from_parsed"] += 1
                continue
            n = len(s["slm_input"].encode("utf-8")) + len(s["raw_response"].encode("utf-8"))
            if max_example_bytes is not None and n > max_example_bytes:
                removed["too_long"] += 1
                continue
            kept.append(Example(s["slm_input"], s["raw_response"], ep["meta"]["episode_id"], s["step_id"]))
    return kept, dict(removed)


def data_identity(examples: list[Example]) -> str:
    h = hashlib.sha256()
    for e in examples:
        h.update(f"{e.episode_id}:{e.step_id}:{len(e.prompt)}:{len(e.response)};".encode())
    return h.hexdigest()[:16]


def encode_example(tok, ex: Example) -> dict:
    p = prompt_ids(tok, ex.prompt)
    r = tok.encode(ex.response) + [tok.eos_id]
    rb = ex.response.encode("utf-8")
    # byte span of the action name inside the response, mapped to response token indices
    a0 = rb.index(b"<action>") + len(b"<action>")
    a1 = rb.index(b"</action>")
    offs, pos = [], 0
    for t in r[:-1]:
        offs.append((pos, pos + len(tok.token_bytes[t])))
        pos += len(tok.token_bytes[t])
    action_tok = [i for i, (s, e) in enumerate(offs) if s < a1 and e > a0]
    return {"ids": p + r, "n_prompt": len(p), "resp_bytes": len(rb), "prompt_bytes": len(ex.prompt.encode("utf-8")),
            "action_tok": action_tok}


def collate(encoded: list[dict], pad_id: int) -> dict:
    T = max(len(e["ids"]) for e in encoded)
    B = len(encoded)
    ids = torch.full((B, T), pad_id, dtype=torch.long)
    attn = torch.zeros(B, T, dtype=torch.bool)
    loss_mask = torch.zeros(B, T - 1, dtype=torch.bool)  # over targets ids[:, 1:]
    action_mask = torch.zeros(B, T - 1, dtype=torch.bool)
    resp_in = torch.zeros(B, T, dtype=torch.bool)  # input positions holding response tokens/EOS
    for i, e in enumerate(encoded):
        n = len(e["ids"])
        ids[i, :n] = torch.tensor(e["ids"])
        attn[i, :n] = True
        loss_mask[i, e["n_prompt"] - 1:n - 1] = True  # predict response tokens + EOS
        resp_in[i, e["n_prompt"]:n] = True
        for j in e["action_tok"]:
            action_mask[i, e["n_prompt"] - 1 + j] = True
    return {"ids": ids, "attn": attn, "loss_mask": loss_mask, "action_mask": action_mask, "resp_in": resp_in,
            "resp_bytes": sum(e["resp_bytes"] for e in encoded),
            "prompt_bytes": sum(e["prompt_bytes"] for e in encoded),
            "raw_bytes": sum(e["resp_bytes"] + e["prompt_bytes"] for e in encoded),
            "prompt_tokens": sum(e["n_prompt"] for e in encoded),
            "resp_tokens": sum(len(e["ids"]) - e["n_prompt"] for e in encoded)}


def response_loss(model, batch, ratio_cfg: dict | None = None):
    dev = next(model.parameters()).device
    ids, attn = batch["ids"].to(dev), batch["attn"].to(dev)
    out = model(ids, attn)
    logits = out["logits"][:, :-1].float()
    tgt = ids[:, 1:]
    nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none").view_as(tgt)
    m = batch["loss_mask"].to(dev)
    nll_sum = (nll * m).sum()
    n_tok = m.sum()
    loss = nll_sum / n_tok
    stats = {"nll_sum": float(nll_sum.detach()), "n_targets": int(n_tok), "resp_bytes": batch["resp_bytes"],
             "prompt_bytes": batch["prompt_bytes"], "prompt_tokens": batch["prompt_tokens"],
             "resp_tokens": batch["resp_tokens"]}
    router = out["aux"].get("router")
    if router:
        bmask, bprob = router[0]
        resp_in = batch["resp_in"].to(dev)
        stats["chunks_prompt"] = int((bmask & attn & ~resp_in).sum())
        stats["chunks_resp"] = int((bmask & resp_in).sum())
        stats["boundary_prob_sum"] = float((bprob.detach().float() * attn).sum())
        stats["positions"] = int(attn.sum())
    if ratio_cfg and ratio_cfg.get("alpha", 0) > 0:
        from .losses import ratio_loss_from_aux
        rl = ratio_loss_from_aux(out["aux"], attn, ratio_cfg["N"])
        loss = loss + ratio_cfg["alpha"] * rl
        stats["ratio_loss_sum"] = float(rl.detach()) * len(ids)
        stats["ratio_n"] = len(ids)
    with torch.no_grad():
        pred = logits.argmax(-1)
        am = batch["action_mask"].to(dev)
        per_ex = ((pred == tgt) | ~am).all(dim=1) & am.any(dim=1)
        stats["action_acc_n"] = int(per_ex.sum())
        stats["action_n"] = int(am.any(dim=1).sum())
    return loss, stats


def summarize(tot: Counter) -> dict:
    out = {"nll_per_target": tot["nll_sum"] / max(1, tot["n_targets"]),
           "bpb": tot["nll_sum"] / (math.log(2) * max(1, tot["resp_bytes"])),
           "action_acc_tf": tot["action_acc_n"] / max(1, tot["action_n"])}
    if tot.get("positions"):
        # specials (BOS/SEP/EOS) are positions but not bytes: bytes/chunk uses raw UTF-8 bytes
        out.update(bytes_per_chunk_prompt=tot["prompt_bytes"] / max(1, tot["chunks_prompt"]),
                   bytes_per_chunk_resp=tot["resp_bytes"] / max(1, tot["chunks_resp"]),
                   bytes_per_chunk=(tot["prompt_bytes"] + tot["resp_bytes"]) / max(1, tot["chunks_prompt"] + tot["chunks_resp"]),
                   mean_boundary_prob=tot["boundary_prob_sum"] / tot["positions"],
                   boundary_rate=(tot["chunks_prompt"] + tot["chunks_resp"]) / tot["positions"])
    if tot.get("ratio_n"):
        out["ratio_loss"] = tot["ratio_loss_sum"] / tot["ratio_n"]
    return out


# --------------------------------------------------------------------------- optimisation

def param_groups(model, base_lr: float, weight_decay: float):
    """AdamW groups. Weight decay applies to matrices only (biases, norms and other 1-D
    parameters are not decayed). Parameters tagged with ``_optim["lr_multiplier"]`` (H-Net
    stage-wise learning-rate modulation, official ``apply_lr_multiplier``) get base_lr * mult."""
    groups: dict[tuple, list] = {}
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        mult = float(getattr(p, "_optim", {}).get("lr_multiplier", 1.0))
        wd = weight_decay if p.dim() >= 2 else 0.0
        groups.setdefault((mult, wd), []).append(p)
    return [{"params": ps, "lr": base_lr * mult, "weight_decay": wd} for (mult, wd), ps in sorted(groups.items())]


def lr_lambda(warmup: int, total: int):
    def f(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        prog = min(1.0, (step - warmup) / max(1, total - warmup))
        return 0.5 * (1 + math.cos(math.pi * prog))
    return f


def grad_norm_of(model, key: str) -> float | None:
    sq = [p.grad.detach().float().pow(2).sum() for n, p in model.named_parameters() if key in n and p.grad is not None]
    return float(torch.stack(sq).sum().sqrt()) if sq else None


@torch.no_grad()
def evaluate(model, tok, examples: list[Example], batch_size: int = 8, ratio_cfg: dict | None = None,
             encoded: list | None = None) -> dict:
    was = model.training
    model.eval()
    enc = encoded if encoded is not None else [encode_example(tok, e) for e in examples]
    tot = Counter()
    for i in range(0, len(enc), batch_size):
        _, st = response_loss(model, collate(enc[i:i + batch_size], tok.pad_id), ratio_cfg)
        tot.update(st)
    model.train(was)
    return {**summarize(tot), "n": len(enc)}


def epoch_order(n: int, seed: int, epoch: int) -> list[int]:
    order = list(range(n))
    random.Random(f"sft:{seed}:{epoch}").shuffle(order)
    return order


# --------------------------------------------------------------------------- checkpoints

def save_checkpoint(path, model, tok, arch: str, opt=None, sched=None, counters=None, cfg=None, extra=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {"arch": arch, "model_cfg": model.cfg.to_dict(), "model": model.state_dict(),
            "tokenizer": tokenizer_spec(tok), "optimizer": opt.state_dict() if opt else None,
            "scheduler": sched.state_dict() if sched else None, "counters": counters or {}, "cfg": cfg or {},
            "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()},
            **(extra or {})}
    tmp = path.with_suffix(".tmp")
    torch.save(blob, tmp)
    tmp.replace(path)


def load_checkpoint(path, device="cpu"):
    """Returns (model, tokenizer, blob); the model is rebuilt from the stored arch + config."""
    from .models import build_model
    blob = torch.load(path, map_location="cpu", weights_only=False)
    tok = load_tokenizer(blob["tokenizer"])
    model = build_model(blob["arch"], blob["model_cfg"])
    model.load_state_dict(blob["model"])
    return model.to(device), tok, blob


def require_student_prompt(blob: dict, path) -> str:
    """A policy must be run on the observation text it was trained on. Checkpoints written before the
    version was recorded cannot be checked: that is reported, not assumed."""
    from .prompts import STUDENT_PROMPT_VERSION
    trained = blob.get("student_prompt_version")
    if trained is None:
        print(f"WARNING: {path} does not record its student prompt version; running it with "
              f"{STUDENT_PROMPT_VERSION} (set CLAT_STUDENT_PROMPT to the version it was trained on)", flush=True)
    elif trained != STUDENT_PROMPT_VERSION:
        raise SystemExit(f"{path} was trained on {trained} observations but this process renders "
                         f"{STUDENT_PROMPT_VERSION}; run with CLAT_STUDENT_PROMPT={trained}")
    return STUDENT_PROMPT_VERSION


# --------------------------------------------------------------------------- training

def train_sft(model, tok, train_ex: list[Example], cfg: dict, val_ex: list[Example] | None = None,
              log=print, out_dir=None, arch: str = "gpt2", resume: bool = True,
              ckpt_extra: dict | None = None) -> dict:
    """cfg keys: lr, betas, weight_decay, grad_clip, warmup_frac, epochs, batch_examples,
    micro_batch, seed; optional: ratio {alpha, N}, eval_every (updates), val_batch,
    milestones (fractions of the total raw-byte budget), save_every (updates), max_updates.
    With ``out_dir`` the run is resumable: ``last.pt`` restores model, optimizer, scheduler,
    counters and RNG; ``metrics.jsonl`` is append-only; ``best.pt`` tracks validation BPB."""
    dev = next(model.parameters()).device
    torch.manual_seed(cfg["seed"])
    enc = [encode_example(tok, e) for e in train_ex]
    val_enc = [encode_example(tok, e) for e in val_ex] if val_ex else None
    n_upd_per_epoch = math.ceil(len(enc) / cfg["batch_examples"])
    total = n_upd_per_epoch * cfg["epochs"]
    if cfg.get("max_updates"):
        total = min(total, cfg["max_updates"])
    opt = torch.optim.AdamW(param_groups(model, cfg["lr"], cfg["weight_decay"]), betas=tuple(cfg["betas"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(int(cfg["warmup_frac"] * total), total))
    counters = {"updates": 0, "raw_bytes_seen": 0, "examples_seen": 0, "train_seconds": 0.0,
                "best_val_bpb": None, "best_update": None, "milestones_done": []}
    ident = {"data": data_identity(train_ex), "tokenizer": tok.identity, "total_updates": total}
    bytes_per_epoch = sum(e["resp_bytes"] + e["prompt_bytes"] for e in enc)
    total_bytes = bytes_per_epoch * cfg["epochs"]
    out_dir = Path(out_dir) if out_dir is not None else None
    hist = []
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        last = out_dir / "last.pt"
        if resume and last.exists():
            blob = torch.load(last, map_location="cpu", weights_only=False)
            if blob["identity"] != ident or blob["cfg"] != cfg:
                raise ValueError(f"{last} was written with different data/tokenizer/config; refusing to resume")
            model.load_state_dict(blob["model"])
            opt.load_state_dict(blob["optimizer"])
            sched.load_state_dict(blob["scheduler"])
            counters = blob["counters"]
            torch.set_rng_state(blob["rng"]["torch"])
            log({"resumed_from_update": counters["updates"]})
        elif (out_dir / "metrics.jsonl").exists():
            (out_dir / "metrics.jsonl").unlink()
    extra = {**(ckpt_extra or {}), "identity": ident}

    def write(rec):
        hist.append(rec)
        log(rec)
        if out_dir is not None:
            with open(out_dir / "metrics.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def ckpt(name):
        if out_dir is not None:
            save_checkpoint(out_dir / name, model, tok, arch, opt, sched, counters, cfg, extra)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    milestones = sorted(cfg.get("milestones", []))
    while counters["updates"] < total:
        u = counters["updates"]
        ep, k = divmod(u, n_upd_per_epoch)
        order = epoch_order(len(enc), cfg["seed"], ep)
        idx = order[k * cfg["batch_examples"]:(k + 1) * cfg["batch_examples"]]
        t0 = time.time()
        model.train()
        opt.zero_grad(set_to_none=True)
        agg = Counter()
        for j in range(0, len(idx), cfg["micro_batch"]):
            part = idx[j:j + cfg["micro_batch"]]
            mb = collate([enc[i] for i in part], tok.pad_id)
            loss, st = response_loss(model, mb, cfg.get("ratio"))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at update {u}")
            (loss * len(part) / len(idx)).backward()
            agg.update(st)
            counters["raw_bytes_seen"] += mb["raw_bytes"]
        router_gn = grad_norm_of(model, "routing_module")
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        sched.step()
        counters["updates"] += 1
        counters["examples_seen"] += len(idx)
        counters["train_seconds"] += time.time() - t0
        rec = {"update": counters["updates"], "epoch": ep, **summarize(agg), "grad_norm": float(gn),
               "router_grad_norm": router_gn, "lr": sched.get_last_lr()[0],
               "raw_bytes_seen": counters["raw_bytes_seen"], "train_seconds": counters["train_seconds"]}
        rec["loss"] = rec["nll_per_target"]
        if dev.type == "cuda":
            rec["peak_vram_mb"] = torch.cuda.max_memory_allocated(dev) / 2 ** 20
        done = counters["updates"] == total
        if val_enc and cfg.get("eval_every") and (counters["updates"] % cfg["eval_every"] == 0 or done):
            rec["val"] = evaluate(model, tok, None, cfg.get("val_batch", cfg["micro_batch"]), cfg.get("ratio"), val_enc)
            if counters["best_val_bpb"] is None or rec["val"]["bpb"] < counters["best_val_bpb"]:
                counters["best_val_bpb"], counters["best_update"] = rec["val"]["bpb"], counters["updates"]
                ckpt("best.pt")
        for m in milestones:
            if m not in counters["milestones_done"] and counters["raw_bytes_seen"] >= m * total_bytes - 0.5:
                counters["milestones_done"].append(m)
                rec.setdefault("milestones", []).append(m)
                ckpt(f"milestone_{int(round(m * 100)):03d}.pt")
        write(rec)
        if done or (cfg.get("save_every") and counters["updates"] % cfg["save_every"] == 0):
            ckpt("last.pt")
    return {"history": hist, "counters": counters, "optimizer": opt, "scheduler": sched, "identity": ident}
