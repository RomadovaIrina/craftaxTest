"""Episode-level success rates. SR[a] = #episodes unlocking a at least once / #episodes."""
from __future__ import annotations

import math

from .env import ACHIEVEMENT_NAMES, GOALS


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def achievement_sr(episode_achievements: list[list[str]]) -> list[dict]:
    """One row per Craftax achievement (all 67, zeros included)."""
    n = len(episode_achievements)
    sets = [set(a) for a in episode_achievements]
    rows = []
    for aid in sorted(ACHIEVEMENT_NAMES):
        name = ACHIEVEMENT_NAMES[aid]
        k = sum(name in s for s in sets)
        lo, hi = wilson(k, n)
        rows.append({"achievement": name, "episodes": k, "n": n, "sr": k / n if n else float("nan"),
                     "ci_low": lo, "ci_high": hi})
    return rows


def goal_sr(episodes: list[dict]) -> list[dict]:
    """``episodes``: dicts with 'goal' and 'goal_reached'."""
    rows = []
    for g in GOALS:
        sub = [e for e in episodes if e["goal"] == g]
        k = sum(bool(e["goal_reached"]) for e in sub)
        lo, hi = wilson(k, len(sub))
        rows.append({"goal": g, "episodes": k, "n": len(sub), "sr": k / len(sub) if sub else float("nan"),
                     "ci_low": lo, "ci_high": hi})
    return rows


def paired_comparison(a: dict[str, bool], b: dict[str, bool], n_boot: int = 10000, seed: int = 0) -> dict:
    """Paired episode-level comparison on shared episode ids (b minus a): difference in success
    rate with a paired-bootstrap 95% interval and the exact two-sided McNemar p-value.
    Episodes, not steps, are the unit of analysis."""
    import random
    ids = sorted(set(a) & set(b))
    n = len(ids)
    if n == 0:
        return {"n": 0}
    d = [int(b[i]) - int(a[i]) for i in ids]
    rng = random.Random(seed)
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    up, down = sum(x == 1 for x in d), sum(x == -1 for x in d)
    k, m = min(up, down), up + down
    p = min(1.0, 2 * sum(math.comb(m, i) for i in range(k + 1)) / 2 ** m) if m else 1.0
    return {"n": n, "sr_a": sum(a[i] for i in ids) / n, "sr_b": sum(b[i] for i in ids) / n, "diff": sum(d) / n,
            "ci_low": boots[int(0.025 * n_boot)], "ci_high": boots[int(0.975 * n_boot) - 1],
            "b_only": up, "a_only": down, "mcnemar_p": p}


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def _cell(eps: list[dict]) -> dict:
    import statistics

    ok = [e for e in eps if e["goal_reached"]]
    bad = [e for e in eps if not e["goal_reached"]]
    died = [e for e in bad if e.get("terminated_by") == "env"]
    known = all(e.get("death") is not None for e in died)  # episodes recorded before vitals existed have no cause
    ret = [e["return_env"] for e in eps]
    return {"n": len(eps), "goal_sr": len(ok) / len(eps) if eps else None,
            "return_env_mean": _mean(ret), "return_env_sd": statistics.pstdev(ret) if len(ret) > 1 else 0.0,
            "return_total_mean": _mean([e["return_total"] for e in eps]),
            "len_mean": _mean([e["n_steps"] for e in eps]),
            "len_median": statistics.median([e["n_steps"] for e in eps]) if eps else None,
            "len_success_mean": _mean([e["n_steps"] for e in ok]), "len_fail_mean": _mean([e["n_steps"] for e in bad]),
            "died": len(died),
            "died_need_zero": sum(bool(e["death"]["need_zero"]) for e in died) if known else None,
            "died_hostile_near": sum(bool(e["death"]["hostile_near"]) for e in died) if known else None,
            "step_limit": sum(bool(e.get("truncated")) for e in bad)}


def episode_metrics(episodes: list[dict]) -> dict:
    """The usual RL numbers for a set of finished episodes, overall ("all") and per goal ("by_goal", in
    order of first appearance): success, environment return (mean, sd) and return with the goal bonus,
    episode length (all / successes / failures), and how failures ended: died (with the two recorded
    circumstances: a need at 0, a hostile creature within 2 cells) or ran into the step limit.
    Return grows with the depth of the goal, so it is only comparable within one goal."""
    by_goal = {g: _cell([e for e in episodes if e["goal"] == g]) for g in dict.fromkeys(e["goal"] for e in episodes)}
    return {"all": _cell(episodes), "by_goal": by_goal}
