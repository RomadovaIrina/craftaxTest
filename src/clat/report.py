"""Build report.html from recorded artifacts only. Missing artifacts render as "not run";
synthetic or smoke artifacts are labelled as such. No number in the report is typed by hand.

Charts are inline SVG (no external assets). Colours: reference categorical slots 1-3
(blue, orange, aqua), fixed per entity; success/failure bars use blue against a neutral."""
from __future__ import annotations

import html
import json
from pathlib import Path

from .metrics import paired_comparison
from .runs import read_jsonl

ENTITY_COLOR = {"gpt2": "var(--s1)", "hybrid": "var(--s2)", "hnet": "var(--s3)",
                "r2": "var(--s1)", "r1": "var(--s2)", "r3": "var(--s3)"}
LABEL = {"gpt2": "GPT-2 (fixed BPE)", "hybrid": "GPT-2 + H-Net", "hnet": "H-Net",
         "gpt2_last": "GPT-2 + BPE (last checkpoint)", "hybrid_last": "GPT-2 + H-Net hybrid (last checkpoint)",
         "hnet_last": "H-Net (last checkpoint)",
         "r1": "R1 hybrid + PPO, development-selected checkpoint", "r2": "R2 GPT-2 + PPO, development-selected checkpoint",
         "r1_last": "R1 hybrid + PPO, full budget (last checkpoint)", "r2_last": "R2 GPT-2 + PPO, full budget (last checkpoint)",
         "r3": "R3 hybrid + PPO + ratio loss, development-selected checkpoint",
         "r3_last": "R3 hybrid + PPO + ratio loss, full budget (last checkpoint)"}
CSS = """
:root{color-scheme:light;--bg:#ffffff;--fg:#191919;--fg2:#666666;--line:#e3e3e3;--neutral:#d9d9d9;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--warn:#fff4d6;--warnfg:#6b4e00;--card:#f7f7f7}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--fg:#efefef;--fg2:#9c9c9c;--line:#3a3a3a;
--neutral:#4a4a4a;--s1:#338ced;--s2:#e76624;--s3:#00a888;--warn:#4a3b10;--warnfg:#ffe7a3;--card:#232323}}
body{font:15px/1.5 system-ui,Segoe UI,Arial,sans-serif;background:var(--bg);color:var(--fg);max-width:1040px;margin:24px auto;padding:0 16px}
h1{font-size:26px}h2{font-size:20px;margin-top:40px;border-top:1px solid var(--line);padding-top:20px}h3{font-size:16px;margin-top:24px}
table{border-collapse:collapse;margin:10px 0;font-size:13.5px;display:block;overflow-x:auto;max-width:100%}th,td{padding:4px 10px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}th{color:var(--fg2);font-weight:600}
.badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;border:1px solid var(--line);color:var(--fg2);margin-left:6px}
.warn{background:var(--warn);color:var(--warnfg);padding:8px 12px;border-radius:6px;margin:10px 0}
.card{background:var(--card);padding:10px 14px;border-radius:6px;margin:10px 0}
pre{background:var(--card);padding:10px;border-radius:6px;overflow-x:auto;font-size:12.5px;white-space:pre-wrap}
svg text{fill:var(--fg);font:12px system-ui,Segoe UI,Arial,sans-serif}svg .sec{fill:var(--fg2)}
.legend span{display:inline-block;margin-right:16px;font-size:13px}.sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-1px}
.fig{overflow-x:auto}.fig svg{min-width:640px}details{margin:8px 0}summary{cursor:pointer;color:var(--fg2)}
"""
esc = html.escape


def load(path):
    p = Path(path) if path else None
    return json.loads(p.read_text(encoding="utf-8")) if p and p.exists() else None


def pct(x, d=1):
    return "–" if x is None or x != x else f"{100 * x:.{d}f}%"


def num(x, d=2):
    if x is None:
        return "–"
    return f"{x:,.{d}f}" if isinstance(x, float) else f"{x:,}"


def badge(kind):
    return f'<span class="badge">{esc(kind)}</span>'


def table(headers, rows):
    h = "".join(f"<th>{esc(str(x))}</th>" for x in headers)
    b = "".join("<tr>" + "".join(f"<td>{x if isinstance(x, str) and x.startswith('<') else esc(str(x))}</td>" for x in r) + "</tr>"
                for r in rows)
    return f"<table><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table>"


def not_run(what, plan=""):
    return f'<div class="card"><b>Not run:</b> {esc(what)}. {plan}</div>'


def sr_bars(rows, title, only_nonzero_note=True):
    """One horizontal 100% bar per achievement: unlocked at least once (colour) vs never (neutral)."""
    W, lab, bar_w, rh = 760, 230, 430, 18
    H = 30 + rh * len(rows)
    out = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{esc(title)}">',
           f'<text x="0" y="14" style="font-weight:600">{esc(title)}</text>']
    for i, r in enumerate(rows):
        y = 26 + i * rh
        w = bar_w * (r["sr"] if r["sr"] == r["sr"] else 0)
        name = r.get("achievement", r.get("goal", "")).replace("_", " ").lower()
        tip = f'{name}: {r["episodes"]}/{r["n"]} episodes ({pct(r["sr"])}); never: {r["n"] - r["episodes"]}'
        out.append(f'<g><title>{esc(tip)}</title><text x="{lab - 8}" y="{y + 11}" text-anchor="end">{esc(name)}</text>'
                   f'<rect x="{lab}" y="{y}" width="{bar_w}" height="{rh - 6}" rx="3" fill="var(--neutral)"/>')
        if w > 0:
            out.append(f'<rect x="{lab}" y="{y}" width="{max(w - (2 if w < bar_w else 0), 1):.1f}" height="{rh - 6}" rx="3" fill="var(--s1)"/>')
        out.append(f'<text class="sec" x="{lab + bar_w + 8}" y="{y + 11}">{pct(r["sr"])} ({r["episodes"]}/{r["n"]})</text></g>')
    out.append("</svg>")
    leg = ('<div class="legend"><span><i class="sw" style="background:var(--s1)"></i>unlocked at least once (SR)</span>'
           '<span><i class="sw" style="background:var(--neutral)"></i>never unlocked</span></div>')
    return leg + "".join(out)


def line_chart(series, title, xlabel, ylabel, ymin=None, ymax=None):
    """series: [(key, label, [(x, y), ...])]. One y-axis; lines are directly labelled."""
    series = [(k, lab, [(x, y) for x, y in pts if y is not None]) for k, lab, pts in series]
    series = [s for s in series if s[2]]
    if not series:
        return ""
    W, H, L, R, T, B = 760, 300, 56, 170, 28, 40
    xs = [x for _, _, p in series for x, _ in p]
    ys = [y for _, _, p in series for _, y in p]
    x0, x1 = min(xs), max(xs) or 1
    y0 = min(ys) if ymin is None else ymin
    y1 = max(ys) if ymax is None else ymax
    if y1 == y0:
        y1 = y0 + 1
    if x1 == x0:
        x1 = x0 + 1
    sx = lambda x: L + (W - L - R) * (x - x0) / (x1 - x0)  # noqa: E731
    sy = lambda y: H - B - (H - T - B) * (y - y0) / (y1 - y0)  # noqa: E731
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="{esc(title)}">',
         f'<text x="0" y="14" style="font-weight:600">{esc(title)}</text>']
    for i in range(5):
        v = y0 + (y1 - y0) * i / 4
        o.append(f'<line x1="{L}" x2="{W - R}" y1="{sy(v):.1f}" y2="{sy(v):.1f}" stroke="var(--line)"/>'
                 f'<text class="sec" x="{L - 6}" y="{sy(v) + 4:.1f}" text-anchor="end">{v:.3g}</text>')
    for i in range(5):
        v = x0 + (x1 - x0) * i / 4
        o.append(f'<text class="sec" x="{sx(v):.1f}" y="{H - B + 16}" text-anchor="middle">{v:,.3g}</text>')
    o.append(f'<text class="sec" x="{(L + W - R) / 2}" y="{H - 4}" text-anchor="middle">{esc(xlabel)}</text>'
             f'<text class="sec" x="{L}" y="{T - 6}">{esc(ylabel)}</text>')
    for k, lab, pts in series:
        c = ENTITY_COLOR.get(k, "var(--s1)")
        d = " ".join(f'{"M" if i == 0 else "L"}{sx(x):.1f},{sy(y):.1f}' for i, (x, y) in enumerate(pts))
        o.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="2"/>')
        for x, y in pts:
            o.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="4" fill="{c}" stroke="var(--bg)" stroke-width="2">'
                     f'<title>{esc(lab)}: {y:.4g} at {x:,.4g}</title></circle>')
        lx, ly = pts[-1]
        o.append(f'<text x="{sx(lx) + 8:.1f}" y="{sy(ly) + 4:.1f}">{esc(lab)}</text>')
    o.append("</svg>")
    leg = '<div class="legend">' + "".join(
        f'<span><i class="sw" style="background:{ENTITY_COLOR.get(k, "var(--s1)")}"></i>{esc(lab)}</span>' for k, lab, _ in series) + "</div>"
    return leg + "".join(o)


def sr_table(rows, key):
    return table([key.capitalize(), "Episodes", "of", "SR", "95% CI (Wilson)"],
                 [[r[key].replace("_", " ").lower(), r["episodes"], r["n"], pct(r["sr"]),
                   f'{pct(r["ci_low"])} – {pct(r["ci_high"])}' if r["n"] else "–"] for r in rows])


def synthetic_banner(flag, what):
    return (f'<div class="warn"><b>Synthetic / smoke artifact.</b> {esc(what)} It verifies the pipeline only and is '
            f'not evidence about any model.</div>') if flag else ""


def stats_section(stats, name):
    if not stats:
        return not_run(name)
    s = synthetic_banner(stats.get("synthetic"), "These episodes come from the scripted offline stub, not a language model.")
    s += f'<p>Teacher: <code>{esc(", ".join(stats["teacher_ids"]))}</code>; prompt <code>{esc(", ".join(stats["prompt_versions"]))}</code>; ' \
         f'{stats["n_episodes_complete"]} complete episodes ({stats["n_incomplete"]} incomplete), {stats["n_steps"]:,} steps.</p>'
    s += sr_bars(stats["achievement_sr"], f'{name}: SR per achievement over {stats["n_episodes_complete"]} episodes')
    s += "<details><summary>Table: achievement / episodes / SR (zeros included)</summary>" + sr_table(stats["achievement_sr"], "achievement") + "</details>"
    s += "<h3>Assigned-goal success</h3>" + sr_table(stats["goal_sr"], "goal")
    el = stats["episode_len"]
    s += table(["Metric", "Value"], [
        ["Goal distribution", ", ".join(f"{k} {v}" for k, v in stats["goal_distribution"].items())],
        ["Episode length mean / median / min / max", f'{el["mean"]:.1f} / {el["median"]} / {el["min"]} / {el["max"]}'],
        ["Ended by goal / death or boss / step limit", f'{stats["ended"]["goal"]} / {stats["ended"]["env"]} / {stats["ended"]["truncated"]}'],
        ["Both tags present", pct(stats["both_tags_rate"])],
        ["Both tags and a valid action", pct(stats["valid_format_rate"])],
        ["Valid action with no effect on the game", pct(stats["ineffective_valid_rate"])],
        ["Parse statuses", ", ".join(f"{k} {v}" for k, v in stats["parse_status"].items())],
        ["Teacher tokens per step (in / out)", f'{stats["usage"]["prompt_tokens_per_step"]:.0f} / {stats["usage"]["completion_tokens_per_step"]:.0f}'],
        ["Kept for supervised training", f'{stats["supervised_filter"]["kept"]:,}; removed: {stats["supervised_filter"]["removed"] or "none"}'],
    ])
    return s


def build(inputs: dict, out_path="report.html") -> str:
    I = inputs  # noqa: E741
    P = []
    P.append(f"<h1>CL-AT: adaptive tokenization for a small Craftax language agent</h1>"
             f"<p>Generated from recorded artifacts. Every section says whether it is a measured result, a smoke check or planned work.</p>")
    links = I.get("links", {})
    P.append(table(["Artifact", "Link"], [[k, f'<a href="{esc(v)}">{esc(v)}</a>' if v else "not provided yet"]
                                         for k, v in links.items()]) if links else "")

    # 0. setup
    P.append("<h2>0. Setup and protocol</h2>")
    pf = load(I.get("preflight"))
    if pf:
        e = pf["env"]
        P.append(table(["Item", "Value"], [["GPU", f'{e.get("gpu")} ({e.get("vram_gb")} GB)'], ["CUDA / torch", f'{e.get("cuda")} / {e.get("torch")}'],
                                           ["mamba_ssm / flash_attn", f'{e.get("mamba_ssm")} / {e.get("flash_attn")}'],
                                           ["Preflight checks failed", ", ".join(pf["failed"]) or "none"]]))
    else:
        P.append(not_run("GPU server preflight (scripts/preflight_gpu.py)"))
    P.append(f'<div class="card">{I.get("protocol_note") or ""}</div>')

    # 1. zero-shot
    P.append("<h2>1. Teacher zero-shot on 30 episodes</h2>" + stats_section(load(I.get("zeroshot_stats")), "Zero-shot"))
    # 2. dataset
    ds = load(I.get("dataset_stats"))
    P.append("<h2>2. Demonstration dataset and quality audit</h2>" + stats_section(ds, "Dataset"))
    zs = load(I.get("zeroshot_stats"))
    if ds and zs:
        z = {r["achievement"]: r for r in zs["achievement_sr"]}
        P.append("<h3>Dataset SR next to zero-shot SR</h3>" + table(
            ["Achievement", "Zero-shot SR", "Dataset SR"],
            [[r["achievement"].replace("_", " ").lower(), f'{pct(z[r["achievement"]]["sr"])} ({z[r["achievement"]]["episodes"]}/{z[r["achievement"]]["n"]})',
              f'{pct(r["sr"])} ({r["episodes"]}/{r["n"]})'] for r in ds["achievement_sr"]]))
    au = load(I.get("audit_summary"))
    P.append("<h3>Explanation audit</h3>")
    if au and any(au.get(k, {}).get("obs_agreement", {}).get("labelled") for k in ("labels.csv", "labels_judge.csv")):
        for k in ("labels.csv", "labels_judge.csv"):
            if k in au and au[k]["obs_agreement"]["labelled"]:
                a = au[k]
                P.append(f'<p>Sample of {au["n_sample"]} steps; labels by {esc(", ".join(a["labellers"]) or "unknown")}.</p>' + table(
                    ["Criterion", "Labelled", "Yes", "Rate", "95% CI"],
                    [[c.replace("_", " "), a[c]["labelled"], a[c]["yes"], pct(a[c]["rate"]), f'{pct(a[c]["ci_low"])} – {pct(a[c]["ci_high"])}']
                     for c in ("obs_agreement", "action_consistency", "goal_relevance")]))
                joint = a.get("all_three", {})
                if joint.get("labelled"):
                    n = joint["labelled"]
                    P.append(f'<p>Passed all three criteria on {round(n * joint["rate"])}/{n} steps ({pct(joint["rate"])}).</p>')
                for ex in a["error_examples"][:4]:
                    P.append(f'<pre>goal: {esc(ex["goal"])} | failed: {esc(", ".join(ex["failed"]))} | {esc(ex["note"])}\n{esc(ex["response"])}</pre>')
        P.append("<p>Agreement between the text and the observation does not show that an explanation describes the model's actual decision process.</p>")
    else:
        P.append(not_run("explanation audit (scripts/audit.py)"))

    # 3. pretraining
    P.append("<h2>3. Supervised pretraining</h2>")
    rows, curves, any_run, smoke = [], [], False, False
    for k, d in (I.get("pretrain") or {}).items():
        d = Path(d)
        summ, params, data = load(d / "summary.json"), load(d / "params.json"), load(d / "data.json")
        if not summ:
            rows.append([LABEL.get(k, k), "not run", "", "", "", "", ""])
            continue
        any_run = True
        smoke |= bool(summ.get("smoke")) or "synthetic" in str(data["data_root"])
        c = summ["counters"]
        rows.append([LABEL.get(k, k), f'{params["total"]:,}', f'{c["raw_bytes_seen"]:,}', c["updates"], f'{c["train_seconds"] / 3600:.2f} h',
                     num(c.get("best_val_bpb"), 4), c.get("best_update") or "–"])
        hist = read_jsonl(d / "metrics.jsonl")
        curves.append((k, LABEL.get(k, k), [(h["raw_bytes_seen"], h["val"]["bpb"]) for h in hist if "val" in h]))
    if any_run:
        P.append(synthetic_banner(smoke, "At least one run below is a smoke run or uses synthetic stub data."))
        P.append(table(["Model", "Parameters", "Raw training bytes read", "Updates", "Train time", "Best val BPB", "at update"], rows))
        P.append(line_chart(curves, "Validation bits per response byte vs raw training bytes read", "raw training bytes read", "BPB"))
        for k, d in (I.get("pretrain") or {}).items():
            pr = load(Path(d) / "params.json")
            if pr:
                P.append(f"<details><summary>{esc(LABEL.get(k, k))}: parameter breakdown</summary>" + table(["Component", "Parameters"], [[a, f"{b:,}"] for a, b in pr.items()]) + "</details>")
    else:
        P.append(not_run("pretraining of the three students"))

    # eval helper
    def eval_block(group, title):
        out, summaries = [], {}
        for k, d in (I.get(group) or {}).items():
            s = load(Path(d) / "summary.json")
            if s:
                summaries[k] = (s, Path(d))
        if not summaries:
            return not_run(title), summaries
        hdr = ["Checkpoint", "Episodes", "Goal SR", "Return (env)", "Episode len", "Valid output", "Fallback", "Tokens in / out", "Bytes in / out", "Chunks in (bytes/chunk)", "Latency s", "Peak VRAM MB"]
        # a PPO checkpoint is one iteration of a run: say which, so an early checkpoint is not read as the full budget
        ppo_at = {k: (s.get("ckpt_counters") or {}) for k, (s, _) in summaries.items()}
        with_steps = any("env_steps" in c for c in ppo_at.values())
        if with_steps:
            hdr.insert(1, "PPO env steps")
        rws = []
        for k, (s, _) in summaries.items():
            c = ppo_at[k]
            at = [f'{c["env_steps"]:,} (iteration {c.get("iteration", "?")})' if "env_steps" in c else "–"] if with_steps else []
            rws.append([LABEL.get(k, k), *at, s["n_episodes"], pct(s["goal_sr_overall"]), num(s["return_env_mean"]), num(s["episode_len_mean"], 1),
                        pct(s["valid_output_rate"]), pct(s["fallback_rate"]), f'{s["tokens_in_mean"]:.0f} / {s["tokens_out_mean"]:.0f}',
                        f'{s["bytes_in_mean"]:.0f} / {s["bytes_out_mean"]:.0f}',
                        f'{s["chunks_prompt_mean"]:.0f} ({s["bytes_per_chunk_prompt"]:.2f})' if "chunks_prompt_mean" in s else "n/a",
                        num(s["decision_latency_s_mean"], 3), num(s.get("peak_vram_mb"), 0)])
        out.append(table(hdr, rws))
        out.append("<p>For GPT-2, tokens are BPE tokens; for byte models, tokens are bytes plus special tokens, and chunks are the internal units after the router. Fewer chunks do not by themselves mean faster decisions: see the latency column.</p>")
        for k, (s, d) in summaries.items():
            out.append(f"<h3>{esc(LABEL.get(k, k))}</h3>" + sr_table(s["goal_sr"], "goal"))
            out.append(sr_bars(s["achievement_sr"], f'{LABEL.get(k, k)}: SR per achievement over {s["n_episodes"]} episodes'))
            eps = read_jsonl(d / "episodes.jsonl")
            ok = next((st for e in eps if e["goal_reached"] for st in e["steps"] if st["parse_status"] == "ok"), None)
            bad = next((st for e in eps if not e["goal_reached"] for st in e["steps"]), None)
            for lab, st in (("Example response from a successful episode", ok), ("Example response from a failed episode", bad)):
                if st:
                    out.append(f'<details><summary>{lab} ({esc(st["parse_status"])})</summary><pre>{esc(st["text"][:1200])}</pre></details>')
        return "".join(out), summaries

    P.append("<h2>4. Gameplay before RL</h2>")
    blk, pre = eval_block("eval_pre", "closed-loop evaluation of pretrained checkpoints")
    P.append(blk)

    # 5. PPO
    P.append("<h2>5. PPO after pretraining</h2>")
    ppo_rows, ppo_curves, inits = [], {"goal": [], "ret": [], "kl": [], "bpc": []}, {}
    pending_ppo = []
    for k, d in (I.get("ppo") or {}).items():
        d = Path(d)
        summ, cfg, logs = load(d / "summary.json"), load(d / "config.json"), read_jsonl(d / "log.jsonl")
        if not logs:
            pending_ppo.append(k)
            continue
        inits[k] = load(d / "init.json")
        c = (summ or {}).get("counters") or {}
        last = logs[-1]
        ppo_rows.append([LABEL.get(k, k) + (" [SMOKE]" if (summ or {}).get("smoke") else ""), c.get("env_steps", last["env_steps"]), c.get("episodes", "–"),
                         c.get("optimizer_steps", "–"), f'{c.get("generated_bytes", 0):,}', f'{c.get("train_seconds", 0) / 3600:.2f} h',
                         cfg["ppo"]["lambda_ratio"], cfg["ppo"]["ratio_N"] if cfg["ppo"]["lambda_ratio"] else "–",
                         num(max(x["identity_max_abs_logp_diff"] for x in logs if "identity_max_abs_logp_diff" in x), 5)])
        ppo_curves["goal"].append((k, LABEL.get(k, k), [(x["env_steps"], x["dev"]["goal_sr"]) for x in logs if "dev" in x]))
        ppo_curves["ret"].append((k, LABEL.get(k, k), [(x["env_steps"], x.get("rollout_return_total")) for x in logs]))
        ppo_curves["kl"].append((k, LABEL.get(k, k), [(x["env_steps"], x.get("approx_kl")) for x in logs]))
        ppo_curves["bpc"].append((k, LABEL.get(k, k), [(x["env_steps"], x.get("bytes_per_chunk")) for x in logs]))
    P.append(f'<div class="card">{I.get("rl_note") or ""}</div>')
    if ppo_rows:
        P.append(table(["Run", "Env steps", "Episodes", "Optimizer steps", "Generated bytes", "Time", "λ ratio", "Target N", "Max |Δ summed log-prob| before update"], ppo_rows))
        if "r1" in inits and "r3" in inits:
            same = inits["r1"]["policy_hash"] == inits["r3"]["policy_hash"] and inits["r1"]["value_head_hash"] == inits["r3"]["value_head_hash"]
            P.append(f'<p>R1 and R3 start from identical policy weights and value head: <b>{"yes" if same else "NO"}</b> '
                     f'(policy {inits["r1"]["policy_hash"]} / {inits["r3"]["policy_hash"]}; value head {inits["r1"]["value_head_hash"]} / {inits["r3"]["value_head_hash"]}).</p>')
        P.append(line_chart(ppo_curves["goal"], "Development goal success rate during PPO", "environment steps", "goal SR (dev)", 0, 1))
        P.append(line_chart(ppo_curves["ret"], "Mean rollout return (environment reward + goal bonus)", "environment steps", "return"))
        P.append(line_chart(ppo_curves["kl"], "Approximate KL per update (sequence level)", "environment steps", "approx. KL"))
        P.append(line_chart(ppo_curves["bpc"], "Bytes per chunk in PPO minibatches (dynamic models)", "environment steps", "bytes / chunk"))
        for k in pending_ppo:
            P.append(not_run(LABEL.get(k, k)))
    else:
        P.append(not_run("PPO runs", "The plan below describes how they are organised."))
    P.append(I.get("rl_plan_html") or "")

    P.append("<h2>6. Gameplay after RL and paired comparison</h2>")
    blk, post = eval_block("eval_post", "evaluation of PPO checkpoints")
    P.append(blk)
    def pair_row(label, dir_a, dir_b):
        a = {e["episode_id"]: bool(e["goal_reached"]) for e in read_jsonl(dir_a / "episodes.jsonl")}
        b = {e["episode_id"]: bool(e["goal_reached"]) for e in read_jsonl(dir_b / "episodes.jsonl")}
        c = paired_comparison(a, b)
        if not c["n"]:
            return [label, 0, "no shared episodes"] + ["–"] * 5
        return [label, c["n"], pct(c["sr_a"]), pct(c["sr_b"]), f'{100 * c["diff"]:+.1f} pp',
                f'{100 * c["ci_low"]:+.1f} to {100 * c["ci_high"]:+.1f} pp', f'{c["b_only"]} / {c["a_only"]}', f'{c["mcnemar_p"]:.3f}']

    pairs = []
    for k, base in (I.get("pairs") or {}).items():
        if k in post and base in pre:
            pairs.append(pair_row(f"{LABEL.get(k, k)} vs its start ({LABEL.get(base, base)})", pre[base][1], post[k][1]))
    if pairs:
        P.append("<h3>Before vs after on the same held-out episodes</h3>" + table(
            ["Comparison", "Episodes", "Goal SR before", "after", "Difference", "95% CI (paired bootstrap)", "Gained / lost", "McNemar p"], pairs))

    cross = []
    for ka, kb, group in (I.get("cross_pairs") or []):
        blk_ = {"eval_pre": pre, "eval_post": post}[group]
        if ka in blk_ and kb in blk_:
            cross.append(pair_row(f"{LABEL.get(kb, kb)} vs {LABEL.get(ka, ka)}", blk_[ka][1], blk_[kb][1]))
    if cross:
        P.append("<h3>Hybrid vs GPT-2 on the same held-out episodes</h3>" + table(
            ["Comparison", "Episodes", "Goal SR GPT-2", "Hybrid", "Difference (Hybrid - GPT-2)", "95% CI (paired bootstrap)", "Gained / lost", "McNemar p"], cross))

    ratio_pairs = [pair_row(f"{LABEL.get(b, b)} vs {LABEL.get(a, a)}", post[a][1], post[b][1])
                   for a, b in I.get("ratio_pairs", []) if a in post and b in post]
    if ratio_pairs:
        P.append("<h3>Effect of the ratio loss on the same held-out episodes</h3>" + table(
            ["Comparison", "Episodes", "Goal SR R1", "Goal SR R3", "Difference (R3 − R1)",
             "95% CI (paired bootstrap)", "Gained / lost", "McNemar p"], ratio_pairs))

    n = max([r[1] for r in pairs + cross], default=0)
    if n > 0:
        group = f", and within a {n // 5}-episode goal group by {100 / (n // 5):.1f} points" if n >= 5 else ""
        P.append(f"<p>The unit is the episode. With {n} episodes one success moves the overall SR by {100 / n:.1f} points{group}.</p>")

    P.append("<h2>7. Analysis, deviations and limitations</h2>" + (I.get("analysis_html") or not_run("analysis (written after the measured runs exist)")))

    extras = {label: load(Path(path) / "summary.json") for label, path in I.get("followup", {}).items()}
    extras = {label: s for label, s in extras.items() if s}
    if extras:
        goals = list(dict.fromkeys(r["goal"] for s in extras.values() for r in s["goal_sr"]))
        rows = []
        for label, s in extras.items():
            per_goal = {r["goal"]: f'{r["episodes"]}/{r["n"]}' for r in s["goal_sr"]}
            n = s["n_episodes"]
            overall = f'{pct(s["goal_sr_overall"])} ({round(n * s["goal_sr_overall"])}/{n})'
            rows.append([label, overall, *(per_goal.get(g, "–") for g in goals), num(s["episode_len_mean"], 1)])
        P.append("<h2>Appendix. Inference-only experiments on development maps</h2>"
                 "<p>All variants use the frozen GPT-2 checkpoint and score the same 43 action names. "
                 "The large development set is separate from the 100 held-out maps in the main comparison.</p>"
                 + table(["Variant", "Goal SR", *(g.replace("_", " ") for g in goals), "Mean episode steps"], rows))
    switch = load(I.get("spatial_switch"))
    if switch:
        names = {"subgoal":"Subgoal alone", "memory":"Memory without frontier search",
                 "weighted":"Continue weighted search", "handoff":"Switch to GPT-2",
                 "remember":"Switch to remembered routes + GPT-2"}
        P.append("<h2>Appendix. When to stop searching for iron</h2>"
                 "<p>These exploratory runs use frozen GPT-2 trained on GPT-OSS data. All arms ask for a "
                 "stone pickaxe first. The last three rows share the exact trajectory up to the first "
                 "lit iron sighting with a suitable pickaxe. Search ranks frontiers by unexplored area "
                 "and nearby stone. The final row disables frontier search at that sighting, retaining "
                 "navigation to known ore only when a route is available. The map uses simulator coordinates "
                 "for alignment and lit cells for contents. The same development maps informed the hypothesis.</p>")
        P.append(table(["Variant", "Maps", "Pickaxe", "Saw ore", "Adjacent", "Mined", "Success", "Median steps from sight to mining on successes"],
                       [[names[k], switch["n"], r["pick"], r["ore"], r["adjacent"], r["iron"],
                         pct(r["iron"]/switch["n"]), r["median_sight_to_mine"]] for k,r in switch["arms"].items()]))
        P.append(table(["Paired change", "Gained", "Lost", "Success change (pp)", "95% paired bootstrap (pp)", "Exact McNemar p"],
                       [[" → ".join(names[n] for n in k.split(" -> ")), p["b_only"], p["a_only"],
                         f'{p["diff"]*100:+.1f}',f'{100*p["ci_low"]:+.1f} to {100*p["ci_high"]:+.1f}',
                         f'{p["mcnemar_p"]:.3g}'] for k,p in switch["pairs"].items()]))
        P.append('<p>Unadjusted exploratory comparisons. Replayed prefixes used the original GPU actions. '
                 'New continuations ran on CPU. <a href="runs/spatial_switch/maps.csv">Per-map results</a> · '
                 '<a href="docs/spatial_switch.md">Evaluation protocol</a></p>')
    early = load(I.get("early_switch"))
    if early:
        names = {"iron":"Iron only", "tree":"Tree + iron", "stone":"Stone + iron", "both":"Tree + stone + iron"}
        P.append("<h3>Earlier switches on the same iron maps</h3>"
                 "<p><strong>Exploratory, privileged localization.</strong> The navigator receives exact "
                 "simulator coordinates. This is a system result on reused development maps. "
                 "It cannot establish that the model learned exploration.</p>"
                 "<p>All variants retain the iron switch with remembered routes. The added rules search "
                 "for a missing resource until it is visible, then use known routes only. GPT-2 handles "
                 "harvesting and crafting. The reference replays the original actions. Each variant shares "
                 "the recorded trajectory until its first different action. These dev comparisons are exploratory.</p>")
        P.append(table(["Search enabled for", "Maps", "Wooden pickaxe", "Stone collected", "Stone pickaxe", "Saw ore", "Mined iron", "Success"],
                       [[names[k],early["n"],r["MAKE_WOOD_PICKAXE"],r["COLLECT_STONE"],r["pick"],r["ore"],r["iron"],pct(r["iron"]/early["n"])]
                        for k,r in early["arms"].items()]))
        P.append(table(["Comparison with iron only", "Outcome", "Gained", "Lost", "Paired change (pp)", "Exact McNemar p"],
                       [[names[k.split()[2]],"Stone pickaxe" if k.endswith("pick") else "Iron",
                         p["b_only"],p["a_only"],f'{100*p["diff"]:+.1f}',f'{p["mcnemar_p"]:.3g}']
                        for k,p in early["pairs"].items() if k.startswith("iron -> ")]))
        P.append('<p><a href="runs/early_switch/maps.csv">Per-map results</a> · '
                 '<a href="runs/early_switch/summary.json">Paired statistics</a></p>')
    if I.get("strict_iron"):
        strict = load(I["strict_iron"]) if Path(I["strict_iron"]).exists() else None
        P.append('<h3>Replication without simulator coordinates</h3>'
                 '<p>On 60 fresh iron maps, the controller aligns successive visible views using the previous '
                 'action and clears its map on ambiguous movement. All arms use the same frozen GPT-2, '
                 'explicit pickaxe subgoal and iron navigation. The hand-coded rules differ only before the '
                 'stone pickaxe. Each episode starts from reset. '
                 '<a href="docs/strict_iron.md">Prespecified comparisons</a> · '
                 '<a href="runs/strict_iron/plan.json">Seeds and code hashes</a></p>')
        if not strict:
            P.append('<p>Pending. Results will be reported after all three runs on every map.</p>')
        else:
            labels = {"iron":"Iron only", "known":"Route to known trees and stone",
                      "search":"Search and route to trees and stone"}
            P.append(table(["Variant","Maps","Stone pickaxe","Saw ore","Mined","Success","Navigation actions","Map resets"],
                           [[labels[a],strict["n"],r["pick"],r["ore"],r["iron"],pct(r["iron"]/strict["n"]),
                             pct(r["forced"]/r["steps"]),r["resets"]] for a,r in strict["arms"].items()]))
            P.append(table(["Search vs","Gained","Lost","Success change (pp)","95% paired bootstrap (pp)","Exact McNemar p"],
                           [[labels[a],r["b_only"],r["a_only"],f'{100*r["diff"]:+.1f}',
                             f'{100*r["ci_low"]:+.1f} to {100*r["ci_high"]:+.1f}',f'{r["mcnemar_p"]:.3g}']
                            for a,r in strict["pairs"].items()]))
            P.append('<p>Interpret the second contrast as confirmatory only if the first is positive '
                     'and significant at 0.05. Different maps prevent a paired comparison with privileged localization.</p>')
    body = "".join(P).replace("<svg ", '<div class="fig"><svg ').replace("</svg>", "</svg></div>")
    doc = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>CL-AT report</title><style>{CSS}</style></head><body>{body}</body></html>'
    Path(out_path).write_text(doc, encoding="utf-8")
    return str(out_path)
