"""Paired comparison of two evaluations of the same manifest (same maps, environment seeds and
sampling seeds): success per goal with the maps gained and lost, steps to goal where both succeed,
and how long and how the failures ran."""
from __future__ import annotations

import math
import statistics


def _median(xs):
    return statistics.median(xs) if xs else None


def sign_test(gained: int, lost: int) -> float:
    """Two-sided exact binomial test of gained vs lost at 1/2; 1.0 when no map changed."""
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def _side(eps: list[dict]) -> dict:
    fails = [e for e in eps if not e["goal_reached"]]
    return {"fail_n": len(fails), "fail_len_median": _median([e["n_steps"] for e in fails]),
            "fail_death": sum(e.get("terminated_by") == "env" for e in fails),
            "fail_limit": sum(bool(e.get("truncated")) for e in fails)}


def _cell(pairs: list[tuple[dict, dict]]) -> dict:
    n = len(pairs)
    both = [(b, v) for b, v in pairs if b["goal_reached"] and v["goal_reached"]]
    gained = sum((not b["goal_reached"]) and v["goal_reached"] for b, v in pairs)
    lost = sum(b["goal_reached"] and not v["goal_reached"] for b, v in pairs)
    return {"n": n, "base_sr": sum(bool(b["goal_reached"]) for b, _ in pairs) / n,
            "variant_sr": sum(bool(v["goal_reached"]) for _, v in pairs) / n,
            "gained": gained, "lost": lost, "sign_p": sign_test(gained, lost), "both_solved": len(both),
            "steps_base_median": _median([b["n_steps"] for b, _ in both]),
            "steps_variant_median": _median([v["n_steps"] for _, v in both]),
            "steps_diff_median": _median([v["n_steps"] - b["n_steps"] for b, v in both]),
            "base": _side([b for b, _ in pairs]), "variant": _side([v for _, v in pairs])}


def paired(base: list[dict], variant: list[dict]) -> dict:
    """Per goal (in order of first appearance) and under "all". Raises unless both runs hold exactly
    the same episodes: a comparison over whatever overlaps would not be the comparison asked for."""
    b, v = {e["episode_id"]: e for e in base}, {e["episode_id"]: e for e in variant}
    if set(b) != set(v) or len(b) != len(base) or len(v) != len(variant):
        raise ValueError(f"the two runs do not cover the same episodes ({len(b)} vs {len(v)}, "
                         f"{len(set(b) ^ set(v))} in only one of them)")
    if not base:
        raise ValueError("the runs hold no episodes")
    out = {}
    for goal in dict.fromkeys(e["goal"] for e in base):
        out[goal] = _cell([(e, v[e["episode_id"]]) for e in base if e["goal"] == goal])
    out["all"] = _cell([(e, v[e["episode_id"]]) for e in base])
    return out


def _n(x, nd=0):
    return "-" if x is None else (f"{x:.{nd}f}" if nd else f"{x:g}")


def render(name_base: str, name_variant: str, d: dict) -> str:
    n_goal = min(c["n"] for g, c in d.items() if g != "all")
    res = 200 * math.sqrt(0.25 / n_goal)
    out = [f"# {name_variant} against {name_base}", "",
           f"Same maps, environment seeds and sampling seeds in both runs. With {n_goal} maps per goal a per-goal "
           f"difference under about {res:.0f} points cannot be told from noise.", "",
           "## Goal success", "",
           f"| Goal | Maps | {name_base} | {name_variant} | Gained / lost | Sign test p |", "|---|---|---|---|---|---|"]
    for g, c in d.items():
        out.append(f"| {g} | {c['n']} | {100 * c['base_sr']:.0f}% | {100 * c['variant_sr']:.0f}% | "
                   f"+{c['gained']} / -{c['lost']} | {c['sign_p']:.2f} |")
    out += ["", "## Steps to goal on maps both solve", "",
            f"| Goal | Maps both solve | {name_base}, median | {name_variant}, median | Median difference per map |",
            "|---|---|---|---|---|"]
    for g, c in d.items():
        diff = c["steps_diff_median"]
        out.append(f"| {g} | {c['both_solved']} | {_n(c['steps_base_median'])} | {_n(c['steps_variant_median'])} | "
                   f"{'-' if diff is None else format(diff, '+g')} |")
    out += ["", "## Episode length on failures", "",
            f"| Goal | {name_base}: failures | median steps | died / step limit | {name_variant}: failures | median steps | died / step limit |",
            "|---|---|---|---|---|---|---|"]
    for g, c in d.items():
        b, v = c["base"], c["variant"]
        out.append(f"| {g} | {b['fail_n']} | {_n(b['fail_len_median'])} | {b['fail_death']} / {b['fail_limit']} | "
                   f"{v['fail_n']} | {_n(v['fail_len_median'])} | {v['fail_death']} / {v['fail_limit']} |")
    return "\n".join(out) + "\n"
