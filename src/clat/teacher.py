"""Response sources for the episode loop: an offline deterministic stub (tests only) and real
LLM teacher clients. Every source returns ``AgentResponse``; retries happen *inside* the
client, before anything is recorded or stepped, and always resend the same messages."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .env import CENTER, decode_observation


@dataclass
class AgentResponse:
    text: str
    finish_reason: str | None = None
    usage: dict = field(default_factory=dict)
    latency_s: float = 0.0
    attempts: int = 1
    errors: list = field(default_factory=list)


class TeacherError(RuntimeError):
    pass


# --------------------------------------------------------------------------- offline stub

class StubTeacher:
    """Deterministic scripted policy for INTEGRATION TESTS ONLY. It is not a language model and
    its outputs must never enter the real demonstration dataset (teacher_id says so).

    It reads only the decoded observation (no privileged state). With ``invalid_every=k`` every
    k-th call returns a malformed response, to exercise invalid-output handling."""

    teacher_id = "offline-stub-v1 (SYNTHETIC - not a real teacher)"
    generation_config = {"type": "scripted", "temperature": None}

    def __init__(self, invalid_every: int = 0):
        self.invalid_every = invalid_every
        self.calls = 0

    def respond(self, ctx: dict) -> AgentResponse:
        self.calls += 1
        if self.invalid_every and self.calls % self.invalid_every == 0:
            bad = ["I will chop the tree. <action>DO</action>",
                   "<reasoning>Moving on.</reasoning><action>CHOP_TREE</action>"]
            return AgentResponse(text=bad[(self.calls // self.invalid_every) % 2], finish_reason="stop")
        reason, action = self._policy(ctx["obs"])
        return AgentResponse(text=f"<reasoning>{reason}</reasoning>\n<action>{action}</action>",
                             finish_reason="stop")

    @staticmethod
    def _policy(obs) -> tuple[str, str]:
        v = decode_observation(obs)
        r0, c0 = CENTER
        facing = {"west": (0, -1), "east": (0, 1), "north": (-1, 0), "south": (1, 0)}[v.facing]
        fr, fc = r0 + facing[0], c0 + facing[1]
        if v.resources["wood"] >= 1 and v.pickaxe == "none":
            near_table = any(v.blocks[r][c] == "CRAFTING_TABLE"
                             for r in range(r0 - 1, r0 + 2) for c in range(c0 - 1, c0 + 2))
            if near_table:
                return "A crafting table is next to me and I have wood, so I craft a wooden pickaxe.", "MAKE_WOOD_PICKAXE"
            if v.resources["wood"] >= 2:
                if v.blocks[fr][fc] in ("GRASS", "SAND", "PATH"):
                    return "I have enough wood and open ground in front of me, so I place a crafting table.", "PLACE_TABLE"
                for name, (dr, dc), act in (("north", (-1, 0), "UP"), ("south", (1, 0), "DOWN"),
                                            ("west", (0, -1), "LEFT"), ("east", (0, 1), "RIGHT")):
                    if v.blocks[r0 + dr][c0 + dc] in ("GRASS", "SAND", "PATH"):
                        return f"I have enough wood; there is open ground to the {name}, so I turn there.", act
        if v.blocks[fr][fc] == "TREE":
            return f"I am facing a tree to the {v.facing} and need wood, so I collect it.", "DO"
        trees = [(abs(r - r0) + abs(c - c0), r, c) for r in range(len(v.blocks))
                 for c in range(len(v.blocks[0])) if v.blocks[r][c] == "TREE"]
        if not trees:
            return "No tree is visible, so I explore west.", "LEFT"
        _, r, c = min(trees)
        if abs(c - c0) > 1 or (r == r0 and abs(c - c0) == 1):
            move = "LEFT" if c < c0 else "RIGHT"
        else:
            move = "UP" if r < r0 else "DOWN"
        return f"The nearest tree is {abs(r - r0)} rows and {abs(c - c0)} columns away, so I move toward it.", move


# --------------------------------------------------------------------------- real teachers

class OpenAICompatTeacher:
    """OpenAI-compatible ``/chat/completions`` client (e.g. immers.cloud, vLLM, OpenRouter).

    The API key is read from the environment variable named by ``api_key_env``; it is never
    stored in configs or records. Rate limits (429), 5xx and timeouts are retried with
    exponential backoff using the *same* messages; generation settings never change mid-run."""

    def __init__(self, base_url: str, model: str, api_key_env: str = "TEACHER_API_KEY",
                 temperature: float = 1.0, max_tokens: int = 1024, timeout: float = 120.0,
                 max_retries: int = 8, backoff_s: float = 2.0, extra_body: dict | None = None,
                 published_params_b: float | None = None, model_card_url: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.timeout, self.max_retries, self.backoff_s = timeout, max_retries, backoff_s
        self.generation_config = {"temperature": temperature, "max_tokens": max_tokens, **(extra_body or {})}
        self.teacher_id = model
        self.meta = {"base_url": self.base_url, "published_params_b": published_params_b,
                     "model_card_url": model_card_url, "client": "openai-compat"}

    def _post(self, payload: dict) -> dict:
        key = os.environ.get(self.api_key_env, "")
        req = urllib.request.Request(
            self.base_url + "/chat/completions", data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {key}"} if key else {})},
            method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def respond(self, ctx: dict) -> AgentResponse:
        payload = {"model": self.model, "messages": ctx["teacher_messages"], **self.generation_config}
        errors, t0 = [], time.time()
        for attempt in range(1, self.max_retries + 1):
            try:
                out = self._post(payload)
                choice = out["choices"][0]
                return AgentResponse(text=choice["message"].get("content") or "",
                                     finish_reason=choice.get("finish_reason"),
                                     usage=out.get("usage") or {}, latency_s=time.time() - t0,
                                     attempts=attempt, errors=errors)
            except urllib.error.HTTPError as e:
                errors.append(f"HTTP {e.code}")
                if e.code not in (408, 409, 429) and e.code < 500:
                    raise TeacherError(f"non-retryable HTTP {e.code}: {e.read()[:300]!r}") from e
                retry_after = e.headers.get("Retry-After") if e.headers else None
                delay = float(retry_after) if retry_after and retry_after.isdigit() else self.backoff_s * 2 ** (attempt - 1)
            except (urllib.error.URLError, TimeoutError, ConnectionError, KeyError, json.JSONDecodeError) as e:
                errors.append(type(e).__name__)
                delay = self.backoff_s * 2 ** (attempt - 1)
            time.sleep(min(delay, 120.0))
        raise TeacherError(f"teacher failed after {self.max_retries} attempts: {errors}")


class OpenCodeTeacher:
    """Non-interactive ``opencode run --model <id> <prompt>`` (the assignment's free option).

    The CLI takes one prompt string, so chat messages are flattened with role headers; the
    flattened text is what the model sees and is recorded. Untested here: opencode is not
    installed on the development machine."""

    def __init__(self, model: str, timeout: float = 300.0, max_retries: int = 5, backoff_s: float = 5.0,
                 published_params_b: float | None = None, model_card_url: str | None = None):
        self.model, self.timeout, self.max_retries, self.backoff_s = model, timeout, max_retries, backoff_s
        self.teacher_id = model
        self.generation_config = {"client": "opencode-cli", "note": "sampling settings controlled by opencode"}
        self.meta = {"published_params_b": published_params_b, "model_card_url": model_card_url}

    @staticmethod
    def flatten(messages: list[dict]) -> str:
        return "\n\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in messages)

    def respond(self, ctx: dict) -> AgentResponse:
        exe = shutil.which("opencode")
        if exe is None:
            raise TeacherError("opencode CLI not found on PATH")
        prompt, errors, t0 = self.flatten(ctx["teacher_messages"]), [], time.time()
        for attempt in range(1, self.max_retries + 1):
            proc = subprocess.run([exe, "run", "--model", self.model, prompt], capture_output=True,
                                  text=True, encoding="utf-8", timeout=self.timeout)
            if proc.returncode == 0 and proc.stdout.strip():
                return AgentResponse(text=proc.stdout, finish_reason=None, latency_s=time.time() - t0,
                                     attempts=attempt, errors=errors)
            errors.append(f"rc={proc.returncode}: {proc.stderr[-200:]}")
            time.sleep(self.backoff_s * 2 ** (attempt - 1))
        raise TeacherError(f"opencode failed after {self.max_retries} attempts: {errors}")


def make_teacher(cfg: dict):
    kind = cfg["type"]
    args = {k: v for k, v in cfg.items() if k not in ("type", "prompt_version", "history_len")}
    if kind == "stub":
        return StubTeacher(**args)
    if kind == "openai_compat":
        return OpenAICompatTeacher(**args)
    if kind == "opencode":
        return OpenCodeTeacher(**args)
    raise ValueError(kind)
