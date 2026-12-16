"""Manifests, pre-action recording, verified crash recovery, and teacher retry behaviour."""
import json
import runpy
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from clat.data import (
    EpisodeLocked, EpisodeStore, ReplayMismatch, check_manifests, make_manifest, run_episode,
)
from clat.env import CraftaxAdapter, obs_from_sparse, obs_hash
from clat.teacher import OpenAICompatTeacher, StubTeacher, TeacherError

PROTO = {"max_steps": 25, "end_on_goal": True, "history_len": 0,
         "prompt_version": "balrog-style-craftax-adaptation-v1"}


def test_collect_warms_jax_and_runs_first_episode_before_workers(tmp_path, monkeypatch):
    rows = make_manifest("synthetic", 2, goals=["collect_iron"])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(rows))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({
        "teacher": {"type": "stub"}, "manifest": str(manifest),
        "out_root": str(tmp_path / "synthetic"), "protocol": PROTO,
    }))
    calls = []

    class WarmupEnv:
        def __init__(self, *_args, **_kwargs):
            calls.append(("reset", threading.current_thread()))

        def step(self, _action):
            calls.append(("step", threading.current_thread()))

    def episode(_store, row, *_args, **_kwargs):
        calls.append((row["episode_id"], threading.current_thread()))
        return {"episode_id": row["episode_id"]}

    monkeypatch.setattr("clat.env.CraftaxAdapter", WarmupEnv)
    monkeypatch.setattr("clat.data.run_episode", episode)
    monkeypatch.setattr("signal.signal", lambda *_args: None)
    script = Path(__file__).resolve().parents[1] / "scripts" / "collect.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--config", str(config), "--workers", "2", "--warmup-first"])
    runpy.run_path(str(script), run_name="__main__")

    assert [name for name, _ in calls] == ["reset", "step", *(r["episode_id"] for r in rows)]
    assert all(thread is threading.main_thread() for _, thread in calls[:3])
    assert calls[-1][1] is not threading.main_thread()


def test_manifests_disjoint_and_stratified():
    ds = make_manifest("dataset", 200, split_counts={"train": 160, "val": 20, "test": 20})
    fin = make_manifest("final_eval", 20)
    dev = make_manifest("dev", 10)
    check_manifests(ds, fin, dev)
    assert len(ds) == 1000
    for g in {r["goal"] for r in ds}:
        sub = [r for r in ds if r["goal"] == g]
        assert sorted({r["split"] for r in sub}) == ["test", "train", "val"]
        assert sum(r["split"] == "train" for r in sub) == 160
    assert make_manifest("dataset", 200, split_counts={"train": 160, "val": 20, "test": 20}) == ds
    with pytest.raises(ValueError):
        check_manifests(ds, ds[:1])


def test_recording_before_step_and_episode_contents(tmp_path):
    store = EpisodeStore(tmp_path)
    row = make_manifest("synthetic", 1, goals=["make_wood_pickaxe"])[0]
    agent = StubTeacher(invalid_every=4)
    res = run_episode(store, row, agent, PROTO, {"id": agent.teacher_id})
    ep = store.load_episode(row["episode_id"])
    meta, steps = ep["meta"], ep["steps"]
    assert meta["status"] == "complete" and meta["n_steps"] == len(steps) == res["n_steps"]
    assert agent.calls == len(steps)
    # decision record precedes its outcome in the append-only log
    kinds = [(r["step_id"], r["kind"]) for r in store.read_records(row["episode_id"])]
    assert kinds == [x for t in range(len(steps)) for x in ((t, "decision"), (t, "outcome"))]
    invalid = [s for s in steps if s["parse_status"] != "ok"]
    assert invalid and all(s["fallback_noop"] and s["executed_action"] == 0 for s in invalid)
    # stored observations reproduce the hashes and chain step to step
    for a, b in zip(steps, steps[1:]):
        assert obs_hash(obs_from_sparse(a["observation_before"])) == a["obs_hash"]
        assert a["next_obs_hash"] == b["obs_hash"]
    # stored executed actions replay to the same observations (determinism)
    env = CraftaxAdapter(row["goal"], row["map_seed"], row["env_seed"], max_steps=PROTO["max_steps"])
    for s in steps:
        assert obs_hash(env.obs) == s["obs_hash"]
        env.step(s["executed_action"])
    # rerun is a no-op
    assert run_episode(store, row, agent, PROTO, {"id": agent.teacher_id})["skipped"] == "complete"


def test_crash_recovery_without_duplicate_steps(tmp_path):
    row = make_manifest("synthetic", 1, goals=["collect_stone"])[0]
    ref_store = EpisodeStore(tmp_path / "ref")
    run_episode(ref_store, row, StubTeacher(invalid_every=5), PROTO, {"id": "stub"})
    ref = ref_store.load_episode(row["episode_id"])["steps"]

    store = EpisodeStore(tmp_path / "crash")
    a1 = StubTeacher(invalid_every=5)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_episode(store, row, a1, PROTO, {"id": "stub"}, crash_after_steps=7)
    recs = store.read_records(row["episode_id"])
    assert recs[-1]["kind"] == "decision" and recs[-1]["step_id"] == 6  # decided, not yet stepped
    # a torn partial line from the crash is tolerated
    with open(store.dir(row["episode_id"]) / "steps.jsonl", "a", encoding="utf-8") as f:
        f.write('{"kind": "outcome", "step_id": 6, "rew')
    # a hard-killed process (no `finally`) would leave its lock: simulate that lock, then a
    # second run must refuse unless explicitly told to steal it
    store.acquire(row["episode_id"])
    with pytest.raises(EpisodeLocked):
        run_episode(store, row, StubTeacher(), PROTO, {"id": "stub"})
    a2 = StubTeacher(invalid_every=5)
    a2.calls = a1.calls  # continue the stub's deterministic invalid schedule
    run_episode(store, row, a2, PROTO, {"id": "stub"}, steal_lock=True)
    assert a2.calls - a1.calls == len(ref) - 7  # the recorded decision was reused, not re-asked
    got = store.load_episode(row["episode_id"])["steps"]
    keys = ["obs_hash", "raw_response", "executed_action", "reward_env", "new_achievements",
            "terminated", "truncated", "next_obs_hash"]
    assert [{k: s[k] for k in keys} for s in got] == [{k: s[k] for k in keys} for s in ref]
    ids = [(r["step_id"], r["kind"]) for r in store.read_records(row["episode_id"])]
    assert len(ids) == len(set(ids))  # every step decided once and stepped once
    assert store.load_episode(row["episode_id"])["meta"]["resumes"] == 1


def test_resume_refuses_changed_protocol(tmp_path):
    row = make_manifest("synthetic", 1, goals=["collect_iron"])[0]
    store = EpisodeStore(tmp_path)
    with pytest.raises(RuntimeError):
        run_episode(store, row, StubTeacher(), PROTO, {"id": "stub"}, crash_after_steps=2)
    with pytest.raises(ReplayMismatch):
        run_episode(store, row, StubTeacher(), {**PROTO, "history_len": 4}, {"id": "stub"}, steal_lock=True)
    with pytest.raises(ReplayMismatch):
        run_episode(store, row, StubTeacher(), PROTO, {"id": "other-teacher"}, steal_lock=True)


def test_openai_client_retries_same_request_on_429():
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body)
            if len(seen) < 3:
                self.send_response(429)
                self.send_header("Retry-After", "0")
                self.end_headers()
                return
            out = {"choices": [{"message": {"content": "<reasoning>r</reasoning><action>DO</action>"},
                                "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        t = OpenAICompatTeacher(f"http://127.0.0.1:{srv.server_port}/v1", "fake-model", backoff_s=0.01)
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        r = t.respond({"teacher_messages": msgs})
        assert r.attempts == 3 and r.errors == ["HTTP 429", "HTTP 429"] and r.usage["completion_tokens"] == 5
        assert all(b == seen[0] for b in seen) and seen[0]["messages"] == msgs
        t2 = OpenAICompatTeacher(f"http://127.0.0.1:{srv.server_port}/v1", "m", max_retries=1, backoff_s=0.0)
        seen.clear()
        with pytest.raises(TeacherError):
            t2.respond({"teacher_messages": msgs})
    finally:
        srv.shutdown()


def test_dead_lock_is_released_but_a_live_one_is_kept(tmp_path, monkeypatch):
    import socket

    from clat import data
    row = make_manifest("synthetic", 1, goals=["collect_stone"])[0]
    store = EpisodeStore(tmp_path)
    lock = store.dir(row["episode_id"])
    lock.mkdir(parents=True)
    (lock / ".lock").write_text(f"999999@{socket.gethostname()}")
    monkeypatch.setattr(data, "_pid_alive", lambda pid: True)   # owner alive: keep out
    with pytest.raises(EpisodeLocked):
        run_episode(store, row, StubTeacher(), PROTO, {"id": "stub"})
    (lock / ".lock").write_text("999999@some-other-machine")    # cannot be checked: keep out
    monkeypatch.setattr(data, "_pid_alive", lambda pid: False)
    with pytest.raises(EpisodeLocked):
        run_episode(store, row, StubTeacher(), PROTO, {"id": "stub"})
    (lock / ".lock").write_text(f"999999@{socket.gethostname()}")  # owner dead on this machine: take over
    assert "n_steps" in run_episode(store, row, StubTeacher(), PROTO, {"id": "stub"})
    assert not (lock / ".lock").exists()


def test_readers_never_rewrite_a_torn_file(tmp_path):
    row = make_manifest("synthetic", 1, goals=["collect_stone"])[0]
    store = EpisodeStore(tmp_path)
    with pytest.raises(RuntimeError, match="simulated crash"):
        run_episode(store, row, StubTeacher(), PROTO, {"id": "stub"}, crash_after_steps=3)
    p = store.dir(row["episode_id"]) / "steps.jsonl"
    with open(p, "a", encoding="utf-8") as f:
        f.write('{"kind": "outcome", "step_id": 2, "rew')
    before = p.read_bytes()
    n = len(store.read_records(row["episode_id"]))
    assert p.read_bytes() == before and n == 5  # 3 decisions + 2 outcomes; the torn line is ignored, not removed
    store.read_records(row["episode_id"], repair=True)
    assert p.read_bytes() != before


def test_stop_signal_starts_nothing_and_leaves_no_lock(tmp_path):
    from clat import data
    row = make_manifest("synthetic", 1, goals=["collect_stone"])[0]
    store = EpisodeStore(tmp_path)
    data.STOP.set()
    try:
        assert run_episode(store, row, StubTeacher(), PROTO, {"id": "stub"}) == {
            "episode_id": row["episode_id"], "skipped": "deadline"}
    finally:
        data.STOP.clear()
    assert not (store.dir(row["episode_id"]) / ".lock").exists()


def test_checkpoint_refuses_other_student_prompt():
    from clat.prompts import STUDENT_PROMPT_VERSION
    from clat.sft import require_student_prompt
    assert require_student_prompt({"student_prompt_version": STUDENT_PROMPT_VERSION}, "x") == STUDENT_PROMPT_VERSION
    assert require_student_prompt({}, "x") == STUDENT_PROMPT_VERSION  # old checkpoint: warned, not blocked
    with pytest.raises(SystemExit):
        require_student_prompt({"student_prompt_version": "student-v0"}, "x")
