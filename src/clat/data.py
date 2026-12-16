"""Seed manifests, crash-safe episode recording, verified replay recovery, and loading.

Episode directory ``<root>/episodes/<episode_id>/``:
    meta.json    episode metadata; rewritten atomically; ``status`` = running | complete
    steps.jsonl  append-only, fsync'd. Per step: a ``decision`` line (written BEFORE the env
                 step: prompts, raw response, parse) then an ``outcome`` line (after the step).
    .lock        exclusive-create lock held while a process runs the episode

Recovery replays the recorded executed actions from the episode seeds and verifies every
observation hash and outcome; a decision without an outcome is executed once with its
recorded response (the agent is not called again). No environment step is ever duplicated in
the record, and a retried network call never steps the environment.
"""
from __future__ import annotations

import json
import os
import random
import socket
import threading
import time
from pathlib import Path

from .env import GOALS, CraftaxAdapter, obs_hash, obs_to_sparse
from .prompts import (
    STUDENT_PROMPT_VERSION, TEACHER_PROMPT_VERSION, executed_action, load_teacher_template,
    parse_response, sha, student_prompt, teacher_messages, teacher_observation_message,
    teacher_system_prompt,
)

ENV_ID = "Craftax-Symbolic-v1"
CRAFTAX_COMMIT = "d8499d3da008f21c8b67404aae72551c9b1d636a"
# Disjoint seed pools per manifest family; a map seed never appears in two families.
SEED_POOLS = {"dev": 10_000_000, "dataset": 20_000_000, "final_eval": 30_000_000,
              "rl_train": 40_000_000, "synthetic": 90_000_000}
POOL_WIDTH = 1_000_000


# --------------------------------------------------------------------------- manifests

def make_manifest(family: str, n_per_goal: int, rng_seed: int = 0,
                  split_counts: dict[str, int] | None = None, goals: list[str] | None = None,
                  id_prefix: str | None = None, exclude_map_seeds=frozenset()) -> list[dict]:
    """Episodes stratified by goal. ``split_counts`` (per goal, e.g. {train:160,val:20,test:20})
    assigns splits by episode; every episode has its own map seed, so splits are grouped by map.
    ``id_prefix`` (default: the family) and ``exclude_map_seeds`` allow a second manifest from the
    same seed pool that shares no map with the first."""
    goals = goals or list(GOALS)
    base = SEED_POOLS[family]
    rng = random.Random(f"{family}:{rng_seed}")
    need = n_per_goal * len(goals)
    offsets = rng.sample(range(POOL_WIDTH // 2), need + len(exclude_map_seeds))
    offsets = [o for o in offsets if base + o not in exclude_map_seeds][:need]
    rows, k = [], 0
    for g in goals:
        splits = []
        if split_counts:
            assert sum(split_counts.values()) == n_per_goal
            for name, n in split_counts.items():
                splits += [name] * n
            rng.shuffle(splits)
        for i in range(n_per_goal):
            off = offsets[k]
            k += 1
            rows.append({"episode_id": f"{id_prefix or family}-{g}-{i:04d}", "goal": g,
                         "map_seed": base + off, "env_seed": base + POOL_WIDTH // 2 + off,
                         "gen_seed": base + off, "split": splits[i] if splits else family})
    return rows


def rl_schedule(iteration: int, n_episodes: int, schedule_seed: int = 0, goals: list[str] | None = None) -> list[dict]:
    """On-policy training episodes for PPO iteration ``iteration``. A pure function of its
    arguments, so every compared run (R1/R2/R3) sees the same maps and instructions in the
    same order. Seeds come from the ``rl_train`` pool, disjoint from dataset/dev/final_eval."""
    goals = goals or list(GOALS)
    base = SEED_POOLS["rl_train"]
    half = POOL_WIDTH // 2
    rows = []
    for j in range(n_episodes):
        k = iteration * n_episodes + j
        off = (schedule_seed * 100_003 + k) % half
        rows.append({"episode_id": f"rl-{iteration:05d}-{j:03d}", "goal": goals[k % len(goals)],
                     "map_seed": base + off, "env_seed": base + half + off, "gen_seed": base + off,
                     "split": "rl_train"})
    return rows


def check_manifests(*manifests: list[dict]) -> None:
    """Raise if any map seed or episode id repeats across or within manifests, or if a map
    seed appears in more than one split."""
    seen_ids, seed_split = set(), {}
    for man in manifests:
        for row in man:
            if row["episode_id"] in seen_ids:
                raise ValueError(f"duplicate episode id {row['episode_id']}")
            seen_ids.add(row["episode_id"])
            prev = seed_split.setdefault(row["map_seed"], (row["split"], row["episode_id"]))
            if prev[1] != row["episode_id"]:
                raise ValueError(f"map seed {row['map_seed']} reused ({prev} vs {row['episode_id']})")


def save_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- recording

class DeadlineReached(RuntimeError):
    """The wall-clock deadline passed; the episode stays partial and resumable."""


def balanced_order(rows: list[dict]) -> list[dict]:
    """Reorder a manifest so that every prefix holds the splits and goals in (nearly) the same
    proportions as the whole manifest. A time-limited collection then yields a balanced subset."""
    groups: dict[tuple, list] = {}
    for r in rows:
        groups.setdefault((r.get("split"), r["goal"]), []).append(r)
    keyed = [((i + 0.5) / len(g), k[1], str(k[0]), r) for k, g in groups.items() for i, r in enumerate(g)]
    return [r for *_, r in sorted(keyed, key=lambda x: x[:3])]


STOP = threading.Event()  # set by a signal handler: running episodes stop at the next step and release their locks


def _pid_alive(pid: int) -> bool | None:
    """True/False on POSIX; None where it cannot be told without side effects (Windows)."""
    if os.name != "posix":
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class ReplayMismatch(RuntimeError):
    pass


class EpisodeLocked(RuntimeError):
    pass


class EpisodeStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "episodes").mkdir(parents=True, exist_ok=True)

    def dir(self, episode_id: str) -> Path:
        return self.root / "episodes" / episode_id

    def status(self, episode_id: str) -> str:
        p = self.dir(episode_id) / "meta.json"
        return load_json(p)["status"] if p.exists() else "missing"

    def acquire(self, episode_id: str, steal: bool = False) -> None:
        d = self.dir(episode_id)
        d.mkdir(parents=True, exist_ok=True)
        lock = d / ".lock"
        if lock.exists():
            # a lock left by a killed run on this machine is released automatically; a lock whose
            # owner is alive (or cannot be checked) is only removed with steal=True
            pid, _, host = lock.read_text(encoding="utf-8", errors="replace").partition("@")
            dead = (host == socket.gethostname() and pid.isdigit() and int(pid) != os.getpid()
                    and _pid_alive(int(pid)) is False)
            if steal or dead:
                lock.unlink(missing_ok=True)
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as e:
            raise EpisodeLocked(f"{episode_id} is locked by another run ({lock}); pass steal=True "
                                "only if that run is dead") from e
        os.write(fd, f"{os.getpid()}@{socket.gethostname()}".encode())
        os.close(fd)

    def release(self, episode_id: str) -> None:
        (self.dir(episode_id) / ".lock").unlink(missing_ok=True)

    def append(self, episode_id: str, record: dict) -> None:
        with open(self.dir(episode_id) / "steps.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def read_records(self, episode_id: str, repair: bool = False) -> list[dict]:
        """A torn final line (crash mid-write) is ignored. Only the run that holds the episode's
        lock passes ``repair=True`` to rewrite the file without it; readers never write."""
        p = self.dir(episode_id) / "steps.jsonl"
        if not p.exists():
            return []
        out = []
        lines = p.read_text(encoding="utf-8").split("\n")
        for i, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                if i >= len(lines) - 2:  # torn final write from a crash
                    if repair:
                        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out),
                                     encoding="utf-8")
                    break
                raise
        return out

    def load_episode(self, episode_id: str) -> dict:
        """Merged view: meta + list of steps (decision fields + outcome fields)."""
        meta = load_json(self.dir(episode_id) / "meta.json")
        steps: dict[int, dict] = {}
        for rec in self.read_records(episode_id):
            steps.setdefault(rec["step_id"], {}).update({k: v for k, v in rec.items() if k != "kind"})
        return {"meta": meta, "steps": [steps[k] for k in sorted(steps)]}

    def iter_complete(self, split: str | None = None):
        for d in sorted((self.root / "episodes").iterdir()):
            if (d / "meta.json").exists():
                meta = load_json(d / "meta.json")
                if meta["status"] == "complete" and (split is None or meta["split"] == split):
                    yield self.load_episode(d.name)


def run_episode(store: EpisodeStore, row: dict, agent, protocol: dict, source_meta: dict,
                steal_lock: bool = False, crash_after_steps: int | None = None,
                deadline: float | None = None) -> dict:
    """Run (or resume) one episode with ``agent.respond(ctx) -> AgentResponse``.

    ``protocol``: max_steps, end_on_goal, history_len, prompt_version.
    ``crash_after_steps``: test hook that raises after that many *new* decisions are recorded
    but before the corresponding env step (simulates a crash at the worst point)."""
    eid = row["episode_id"]
    if protocol.get("inventory_plan") and (row.get("split") != "dev" or
            protocol.get("prompt_version") != "balrog-style-craftax-adaptation-v7"):
        raise ReplayMismatch("inventory_plan is a v7 dev-only ablation")
    if store.status(eid) == "complete":
        return {"episode_id": eid, "skipped": "complete"}
    if STOP.is_set() or (deadline is not None and time.time() > deadline):
        return {"episode_id": eid, "skipped": "deadline"}
    store.acquire(eid, steal=steal_lock)
    try:
        return _run_locked(store, row, agent, protocol, source_meta, crash_after_steps, deadline)
    finally:
        store.release(eid)


def _run_locked(store, row, agent, protocol, source_meta, crash_after_steps, deadline=None):
    eid = row["episode_id"]
    meta_path = store.dir(eid) / "meta.json"
    goal_text = GOALS[row["goal"]][0]
    template = load_teacher_template(protocol.get("prompt_version", TEACHER_PROMPT_VERSION))
    system = teacher_system_prompt(goal_text, template)
    history_len = int(protocol.get("history_len", 0))
    from .v8 import VERSION, Recent, user_message
    from .env import ACTION_NAMES, decode_observation
    v8 = protocol.get("prompt_version") == VERSION or protocol.get("inventory_plan", False)
    if v8 and (STUDENT_PROMPT_VERSION != "student-v4" or history_len):
        raise ReplayMismatch("v8 requires student-v4 and no raw chat history")
    memory = Recent() if v8 and protocol.get("recent_memory", False) else None
    if meta_path.exists():
        meta = load_json(meta_path)
        if v8 and (meta["teacher_system_prompt"] != system or meta["source"] != source_meta):
            raise ReplayMismatch("v8 system prompt or teacher settings changed")
        for k in ("map_seed", "env_seed", "goal"):
            if meta[k] != row[k]:
                raise ReplayMismatch(f"manifest {k} differs from recorded meta")
        if meta["protocol"] != protocol or meta["source"]["id"] != source_meta["id"]:
            raise ReplayMismatch("protocol or response source changed for a partially recorded episode")
        if meta.get("student_prompt_version", STUDENT_PROMPT_VERSION) != STUDENT_PROMPT_VERSION:
            raise ReplayMismatch(f"{eid} was started with {meta['student_prompt_version']}, now "
                                 f"{STUDENT_PROMPT_VERSION}: its stored student inputs would be mixed")
        meta["resumes"] = meta.get("resumes", 0) + 1
    else:
        meta = {**row, "status": "running", "env_id": ENV_ID, "craftax_commit": CRAFTAX_COMMIT,
                "instruction": goal_text, "protocol": protocol, "source": source_meta,
                "teacher_prompt_version": protocol.get("prompt_version", TEACHER_PROMPT_VERSION),
                "teacher_system_prompt": system, "teacher_system_prompt_sha": sha(system),
                "student_prompt_version": STUDENT_PROMPT_VERSION, "started_at": time.time(),
                "resumes": 0}
    save_json(meta_path, meta)

    env = CraftaxAdapter(row["goal"], row["map_seed"], row["env_seed"],
                         max_steps=protocol["max_steps"], end_on_goal=protocol["end_on_goal"])
    records = store.read_records(eid, repair=True)
    decisions = {r["step_id"]: r for r in records if r["kind"] == "decision"}
    outcomes = {r["step_id"]: r for r in records if r["kind"] == "outcome"}
    history: list[tuple[str, str]] = []
    totals = {"reward_env": 0.0, "steps": 0, "invalid": 0}
    new_decisions = 0
    last = None

    t = 0
    while not env.done:
        if (STOP.is_set() or (deadline is not None and time.time() > deadline)) and t not in decisions:
            raise DeadlineReached(eid)
        obs = env.obs
        h = obs_hash(obs)
        teacher_user = user_message(obs, row["goal"], memory) if v8 else teacher_observation_message(obs)
        if t in decisions:  # recorded already: verify, do not call the agent again
            dec = decisions[t]
            if v8 and dec["teacher_messages_wo_system"][-1]["content"] != teacher_user:
                raise ReplayMismatch(f"{eid} step {t}: v8 prompt or memory changed")
            if dec["obs_hash"] != h:
                raise ReplayMismatch(f"{eid} step {t}: observation hash {h} != recorded {dec['obs_hash']}")
        else:
            if outcomes and max(outcomes) >= t:
                raise ReplayMismatch(f"{eid}: outcome without decision at step {t}")
            slm_input = student_prompt(obs, goal_text)
            msgs = teacher_messages(system, history, teacher_user, history_len)
            ctx = {"obs": obs, "slm_input": slm_input, "teacher_messages": msgs, "goal": row["goal"], "t": t}
            resp = agent.respond(ctx)
            parsed = parse_response(resp.text)
            act, fallback = executed_action(parsed)
            dec = {"kind": "decision", "step_id": t, "obs_hash": h,
                   "observation_before": obs_to_sparse(obs), "slm_input": slm_input,
                   "teacher_messages_wo_system": msgs[1:],
                   "raw_response": resp.text, "parse_status": parsed.status,
                   "parsed_reasoning": parsed.reasoning, "parsed_action": parsed.action_name,
                   "executed_action": act, "fallback_noop": fallback,
                   "finish_reason": resp.finish_reason, "usage": resp.usage,
                   "latency_s": resp.latency_s, "attempts": resp.attempts, "errors": resp.errors,
                   "wall_time": time.time()}
            store.append(eid, dec)  # raw response is durable before the env step
            decisions[t] = dec
            new_decisions += 1
            if crash_after_steps is not None and new_decisions >= crash_after_steps:
                raise RuntimeError("simulated crash after recording a decision")
        if memory is not None:
            memory.remember(decode_observation(obs), ACTION_NAMES[dec["executed_action"]])
        res = env.step(dec["executed_action"])
        out = {"kind": "outcome", "step_id": t, "reward_env": res.reward_env,
               "new_achievements": res.new_achievements, "terminated": res.terminated,
               "truncated": res.truncated, "terminated_by": res.terminated_by,
               "goal_reached": res.goal_reached, "state_changed": res.state_changed,
               "next_obs_hash": obs_hash(res.obs)}
        if t in outcomes:
            rec = {k: v for k, v in outcomes[t].items() if k in out}
            if rec != out:
                raise ReplayMismatch(f"{eid} step {t}: replayed outcome differs: {rec} vs {out}")
        else:
            store.append(eid, out)
            outcomes[t] = out
        history.append((teacher_user, dec["raw_response"]))
        totals["reward_env"] += res.reward_env
        totals["steps"] += 1
        totals["invalid"] += int(dec["fallback_noop"])
        last = res
        t += 1

    meta.update(status="complete", finished_at=time.time(), n_steps=totals["steps"],
                return_env=totals["reward_env"], n_invalid=totals["invalid"],
                achievements=env.unlocked_achievements(), goal_reached=env.goal_reached,
                terminated=last.terminated, truncated=last.truncated, terminated_by=last.terminated_by)
    save_json(meta_path, meta)
    return {"episode_id": eid, **{k: meta[k] for k in ("n_steps", "return_env", "goal_reached", "achievements")}}
