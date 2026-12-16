"""Training curves of PPO runs from their log.jsonl: the usual RL plots, one metric per panel.

    python scripts/plot_training.py --run "R2 GPT-2=runs/final/ppo_v2/r2_gpt2_ppo_v2_s0" \
        --run "R1 hybrid=runs/final/ppo_v2/r1_hybrid_ppo_v2_s0" --out runs/final/plots/ppo_v2

Writes <out>/training_curves.png (return, success, length, deaths, KL, clipped share, critic, step size,
entropy against environment steps), <out>/training_by_goal.png (success, return and length per goal; only
for logs that record them) and <out>/training_curves.json (the plotted numbers). Thin lines are single
rollouts, thick lines the mean of the last 5. Points on the success panel are development-map evaluations.
Training rollouts use different maps every iteration; they are not an evaluation."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.runs import read_jsonl, write_json  # noqa: E402

COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # fixed order: a run keeps its colour
INK, MUTED, GRID = "#1f2328", "#6b7280", "#e5e7eb"
GOAL_TITLES = {"place_table": "Place table", "make_wood_pickaxe": "Make wood pickaxe", "collect_stone": "Collect stone",
               "make_stone_pickaxe": "Make stone pickaxe", "collect_iron": "Collect iron"}

ap = argparse.ArgumentParser()
ap.add_argument("--run", action="append", required=True, help='"Label=run directory" (holds log.jsonl); repeat per run')
ap.add_argument("--out", required=True)
ap.add_argument("--smooth", type=int, default=5)
args = ap.parse_args()

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

runs = []
for spec in args.run:
    label, path = spec.split("=", 1)
    recs = read_jsonl(Path(path) / "log.jsonl")
    its = [r for r in recs if r.get("rollout_goal_sr") is not None]
    if not its:
        sys.exit(f"{path}: no training iterations in log.jsonl")
    runs.append({"label": label, "its": its, "dev": [r for r in recs if r.get("dev")]})


def smooth(ys, k):
    out = []
    for i in range(len(ys)):
        w = [y for y in ys[max(0, i - k + 1): i + 1] if y is not None]
        out.append(sum(w) / len(w) if w else None)
    return out


def series(run, key):
    xs = [r["env_steps"] for r in run["its"]]
    ys = [key(r) if callable(key) else r.get(key) for r in run["its"]]
    return xs, ys


def style(ax, title, ylabel=None, pct=False):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x / 1000:.0f}k")
    if pct:
        ax.yaxis.set_major_formatter(lambda y, _: f"{100 * y:.0f}%")
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8, color=MUTED)


def draw(ax, key, raw=True):
    """One line per run; returns whether any run had this metric."""
    any_data = False
    for i, run in enumerate(runs):
        xs, ys = series(run, key)
        pts = [(x, y) for x, y in zip(xs, ys) if y is not None]
        if not pts:
            continue
        any_data = True
        if raw:
            ax.plot(*zip(*pts), color=COLORS[i], linewidth=0.8, alpha=0.35)
        sm = [(x, y) for x, y in zip(xs, smooth(ys, args.smooth)) if y is not None]
        ax.plot(*zip(*sm), color=COLORS[i], linewidth=2, label=run["label"])
    if not any_data:
        ax.text(0.5, 0.5, "not recorded in these logs", transform=ax.transAxes, ha="center", va="center",
                fontsize=8, color=MUTED)
    return any_data


def frac(k):
    return lambda r: None if r.get(k) is None else r[k] / r["rollout_episodes"] if r.get("rollout_episodes") else None


PANELS = [
    ("Episode return (environment reward)", "rollout_return_env", False),
    ("Goal success in training rollouts", "rollout_goal_sr", True),
    ("Episode length, steps", "rollout_len", False),
    ("Episodes ending in death", frac("rollout_died"), True),
    ("Policy change per update (approx. KL)", "approx_kl", False),
    ("Samples outside the clip range", "clip_frac", True),
    ("Critic: explained variance, held out", "value_ev_before_fit", False),
    ("Critic loss", "v_loss", False),
    ("Policy learning rate", "lr", False),
    ("Gradient norm before clipping", "grad_norm", False),
    ("Policy entropy per response token, nats", "entropy_per_token", False),
    ("Entropy of executed actions, nats", "action_entropy", False),
]
fig, axes = plt.subplots(4, 3, figsize=(13, 12.5), sharex=True)
for ax, (title, key, pct) in zip(axes.flat, PANELS):
    style(ax, title, pct=pct)
    if key == "lr":  # a setting, not a noisy measurement: draw it as it was
        for i, run in enumerate(runs):
            pts = [(x, y) for x, y in zip(*series(run, key)) if y is not None]
            if pts:
                ax.step(*zip(*pts), where="post", color=COLORS[i], linewidth=2, label=run["label"])
    else:
        draw(ax, key)
    if key == "rollout_goal_sr":
        for i, run in enumerate(runs):  # development-map evaluations of the same policy, as points
            pts = [(r.get("env_steps", 0), r["dev"]["goal_sr"]) for r in run["dev"]]
            if pts:
                ax.plot(*zip(*pts), "o", color=COLORS[i], markersize=5, markeredgecolor="white", markeredgewidth=1.5)
        ax.set_ylim(-0.03, 1.03)
    if key == "lr":
        ax.set_yscale("log")
    if key == frac("rollout_died") or pct and key != "rollout_goal_sr":
        ax.set_ylim(bottom=0)
for ax in axes[-1]:
    ax.set_xlabel("Environment steps", fontsize=8, color=MUTED)
handles, labels = axes.flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=len(runs), frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.965))
fig.suptitle("PPO training curves", fontsize=14, color=INK, x=0.06, ha="left", y=0.985)
fig.text(0.06, 0.012, f"Thin lines: single rollouts. Thick lines: mean of the last {args.smooth}. Points: development maps. "
         "Training rollouts use new maps every iteration.", fontsize=8, color=MUTED)
fig.tight_layout(rect=(0.02, 0.025, 1, 0.94))
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "training_curves.png", dpi=140)
plt.close(fig)

goals = [g for g in GOAL_TITLES if any(g in (r.get("rollout_by_goal") or {}) for run in runs for r in run["its"])]
if goals:
    rows = [("Goal success", "goal_sr", True), ("Episode return (environment reward)", "return_env_mean", False),
            ("Episode length, steps", "len_mean", False), ("Episodes ending in death", "died", True)]
    fig, axes = plt.subplots(len(rows), len(goals), figsize=(3.3 * len(goals), 2.6 * len(rows) + 1), sharex=True, squeeze=False)
    for ri, (title, k, pct) in enumerate(rows):
        for ci, goal in enumerate(goals):
            ax = axes[ri][ci]
            style(ax, f"{GOAL_TITLES[goal]}\n{title}" if ri == 0 else title, pct=pct)

            def key(r, goal=goal, k=k):
                c = (r.get("rollout_by_goal") or {}).get(goal)
                if not c or c.get(k) is None:
                    return None
                return c[k] / c["n"] if k == "died" else c[k]
            draw(ax, key, raw=False)
            if pct:
                ax.set_ylim(-0.03, 1.03)  # a line at 0% or 100% stays visible
    for ax in axes[-1]:
        ax.set_xlabel("Environment steps", fontsize=8, color=MUTED)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(runs), frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.97))
    fig.suptitle("PPO training, per goal", fontsize=14, color=INK, x=0.04, ha="left", y=0.99)
    fig.text(0.04, 0.01, f"Mean of the last {args.smooth} rollouts (about {runs[0]['its'][0].get('rollout_episodes', '?')} episodes "
             "each, a fifth of them per goal).", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0.01, 0.025, 1, 0.94))
    fig.savefig(out / "training_by_goal.png", dpi=140)
    plt.close(fig)

keep = ("iteration", "env_steps", "rollout_episodes", "rollout_return_env", "rollout_return_env_sd", "rollout_goal_sr",
        "rollout_len", "rollout_died", "rollout_died_need_zero", "approx_kl", "clip_frac", "value_ev_before_fit", "v_loss",
        "pg_loss", "lr", "grad_norm", "entropy_per_token", "action_entropy", "rollout_by_goal", "dev")
write_json(out / "training_curves.json", {run["label"]: [{k: r[k] for k in keep if k in r} for r in run["its"]] for run in runs})
print("wrote", out / "training_curves.png", "| per goal:", bool(goals))
