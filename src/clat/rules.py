"""Rules for the action point (see ``clat.slot``): each turns the model's 43 action scores into
``(tau, bias)`` for ``pi(a | s) ~ exp(l / tau + bias)``. The language model is never changed.

A rule may keep per-episode state (``start``), choose the prompt goal (``prompt_goal``),
observe each view (``observe``) and act at the action point (``decide``)."""
from __future__ import annotations

import torch

from .env import ACTION_IDS, ACTION_NAMES, CENTER
from .explore import ExploredMap, MOVES
from .iron import GOAL as IRON_GOAL, MINING_PICKAXES, REFERENCE_GOAL

N_ACTIONS = len(ACTION_NAMES)


class Rule:
    """Control: the model's own distribution over the 43 valid names (tau 1, no bias)."""
    name = "control"

    def start(self, row: dict, env):
        return None

    def observe(self, state, view, pos: tuple[int, int, int]) -> None:
        pass

    def prompt_goal(self, state, view, goal: str) -> str:
        return goal

    def decide(self, state, view, goal: str, l: torch.Tensor, feat) -> tuple[float, torch.Tensor]:
        return 1.0, torch.zeros(N_ACTIONS)

    def describe(self) -> dict:
        return {"rule": self.name}


class FixedTemperature(Rule):
    """One temperature for every state: below 1 exploits the model's preference, above 1 explores."""
    name = "temperature"

    def __init__(self, tau: float):
        if not tau > 0:
            raise ValueError(f"tau must be positive, got {tau}")
        self.tau = float(tau)

    def decide(self, state, view, goal, l, feat):
        return self.tau, torch.zeros(N_ACTIONS)

    def describe(self):
        return {"rule": self.name, "tau": self.tau}


def _stage(view, goal: str, explored) -> tuple[str | None, bool]:
    """(block the current stage needs, whether it is in the current view)."""
    from .env import TOOL_LEVELS
    from .explore import needed_block

    r0, c0 = CENTER
    table_near = any(view.blocks[r][c] == "CRAFTING_TABLE" for r in range(r0 - 1, r0 + 2) for c in range(c0 - 1, c0 + 2))
    need = needed_block(goal, view.resources["wood"], view.resources["stone"], TOOL_LEVELS.index(view.pickaxe),
                        table_near, explored.knows("CRAFTING_TABLE"))
    return need, need is not None and any(need in row for row in view.blocks)


class FrontierRule(Rule):
    """Experiment 1. While the block the current stage needs is not in view, the one move that heads
    for a remembered block of that kind, or else for the most revealing unexplored frontier
    (``clat.explore``), gets ``beta`` added to its score. The model's own preferences stay in play."""
    name = "frontier"

    def __init__(self, beta: float, weighted: bool):
        self.beta, self.weighted = float(beta), bool(weighted)

    def start(self, row, env):
        return {"map": ExploredMap(), "pos": None}

    def observe(self, state, view, pos):
        state["map"].update(pos, view)
        state["pos"] = pos

    def decide(self, state, view, goal, l, feat):
        bias = torch.zeros(N_ACTIONS)
        need, in_view = _stage(view, goal, state["map"])
        if need is not None and not in_view:
            move = state["map"].first_step(state["pos"], need, self.weighted)
            if move is not None:
                bias[ACTION_NAMES.index(move)] = self.beta
        return 1.0, bias

    def describe(self):
        return {"rule": self.name, "beta": self.beta, "weighted": self.weighted}


_FACING = {"north": "UP", "south": "DOWN", "west": "LEFT", "east": "RIGHT"}
_MOVE_DELTA = {"UP": (-1, 0), "DOWN": (1, 0), "LEFT": (0, -1), "RIGHT": (0, 1)}


class SurvivalRule(FrontierRule):
    """Diagnostic arm: the frontier rule plus three reflexes that neither the teacher nor the students
    show (they never drink, eat or sleep, and most failed episodes end with a need at 0).
    When drink, food or (with ``sleep``) energy falls to ``low`` the action that serves it gets ``beta``,
    until the need is back at ``high``: walk to water and DO facing it; walk to a cow and DO facing it;
    SLEEP. A large ``beta`` (1000 in run_followup.sh) makes that action certain: the students were never
    shown these actions, so their own score for them can be very low.
    Otherwise the model acts as in the frontier rule with ``frontier_beta`` (0 = the model alone).
    It answers one question: how much goal success is lost to dying of neglect. It is a hand-written
    controller on top of the frozen model, not something the model learned."""
    name = "survival"

    def __init__(self, beta: float, frontier_beta: float = 0.0, weighted: bool = False, low: int = 3, high: int = 7,
                 sleep: bool = True):
        super().__init__(frontier_beta, weighted)
        self.reflex, self.low, self.high, self.sleep = float(beta), int(low), int(high), bool(sleep)

    def start(self, row, env):
        return {**super().start(row, env), "serving": None}

    def _need(self, state, view) -> str | None:
        level = {"drink": view.drink, "food": view.food}
        if self.sleep:
            level["sleep"] = view.energy
        cur = state["serving"]
        if cur is not None and level[cur] >= self.high:
            cur = None
        if cur is None:  # the most urgent need at or below the threshold; thirst first on a tie
            low = [k for k in level if level[k] <= self.low]
            cur = min(low, key=lambda k: level[k]) if low else None
        state["serving"] = cur
        return cur

    @staticmethod
    def _use(view, target) -> str | None:
        """``target`` = (row, col) in the view, next to the player: DO if facing it, else the move that turns to it."""
        d = (target[0] - CENTER[0], target[1] - CENTER[1])
        move = next((m for m, delta in _MOVE_DELTA.items() if delta == d), None)
        return None if move is None else ("DO" if _FACING.get(view.facing) == move else move)

    def _serve(self, state, view, need: str) -> str | None:
        r0, c0 = CENTER
        if need == "sleep":
            return None if view.sleeping else "SLEEP"
        if need == "drink":
            near = [(r0 + dr, c0 + dc) for dr, dc in _MOVE_DELTA.values() if view.blocks[r0 + dr][c0 + dc] == "WATER"]
            return self._use(view, near[0]) if near else state["map"].first_step(state["pos"], "WATER", False)
        cows = [(e.row, e.col) for e in view.creatures if e.cls == 1]  # passive creatures: cows on the surface
        near = [c for c in cows if abs(c[0] - r0) + abs(c[1] - c0) == 1]
        if near:
            return self._use(view, near[0])
        if cows:
            pos = state["pos"]
            return state["map"].step_towards(pos, [(pos[0] + r - r0, pos[1] + c - c0) for r, c in cows])
        return state["map"].first_step(state["pos"], "COW", False)  # no block is called COW: heads for the frontier

    def decide(self, state, view, goal, l, feat):
        need = self._need(state, view)
        if need is None:
            return super().decide(state, view, goal, l, feat)
        bias = torch.zeros(N_ACTIONS)
        act = self._serve(state, view, need)
        if act is not None:
            bias[ACTION_NAMES.index(act)] = self.reflex
        return 1.0, bias

    def describe(self):
        return {"rule": self.name, "beta": self.reflex, "frontier_beta": self.beta, "weighted": self.weighted,
                "low": self.low, "high": self.high, "sleep": self.sleep}


class StateTemperature(Rule):
    """Experiment 3a, rule arm. ``low`` when the block the current stage needs is in view or nothing
    needs to be found (act on the model's preference), ``high`` while searching (explore)."""
    name = "state_temperature"

    def __init__(self, low: float, high: float):
        if not (low > 0 and high > 0):
            raise ValueError(f"temperatures must be positive, got {low}, {high}")
        self.low, self.high = float(low), float(high)

    def start(self, row, env):
        return {"map": ExploredMap()}  # only to know whether a crafting table has been seen

    def observe(self, state, view, pos):
        state["map"].update(pos, view)

    def decide(self, state, view, goal, l, feat):
        need, in_view = _stage(view, goal, state["map"])
        return (self.low if need is None or in_view else self.high), torch.zeros(N_ACTIONS)

    def describe(self):
        return {"rule": self.name, "low": self.low, "high": self.high}


class IronSubgoal(Rule):
    """Ask the frozen model for a stone pickaxe until it has one."""
    name = "iron_subgoal"

    def prompt_goal(self, state, view, goal):
        if goal == IRON_GOAL and view.pickaxe not in MINING_PICKAXES:
            return REFERENCE_GOAL
        return goal


class IronSubgoalSearch(IronSubgoal):
    """After crafting, take a known route to iron or reveal more terrain."""
    name = "iron_subgoal_search"

    def start(self, row, env):
        return {"map": ExploredMap(), "pos": None}

    def observe(self, state, view, pos):
        state["map"].update(pos, view)
        state["pos"] = pos

    def decide(self, state, view, goal, l, feat):
        r, c = CENTER
        if (goal != IRON_GOAL or view.pickaxe not in MINING_PICKAXES or
                any(view.blocks[r + dr][c + dc] == "IRON" for _, (dr, dc) in MOVES)):
            return super().decide(state, view, goal, l, feat)
        move = state["map"].first_step(state["pos"], "IRON", weighted=False, explore_if_blocked=True)
        if move is None:
            return super().decide(state, view, goal, l, feat)
        dr, dc = _MOVE_DELTA[move]
        if any((e.row, e.col) == (r + dr, c + dc) for e in view.creatures):
            return super().decide(state, view, goal, l, feat)
        bias = torch.full_like(l, -torch.inf)
        bias[ACTION_IDS[move]] = 0.0
        return 1.0, bias


def make_rule(cfg: dict | None):
    """``{"rule": name, ...parameters}`` -> rule object; None -> None (plain generation)."""
    if not cfg:
        return None
    kind = cfg.get("rule")
    if kind == "control":
        return Rule()
    if kind == "temperature":
        return FixedTemperature(cfg["tau"])
    if kind == "frontier":
        return FrontierRule(cfg["beta"], bool(cfg.get("weighted", False)))
    if kind == "survival":
        return SurvivalRule(cfg["beta"], cfg.get("frontier_beta", 0.0), bool(cfg.get("weighted", False)),
                            cfg.get("low", 3), cfg.get("high", 7), bool(cfg.get("sleep", True)))
    if kind == "state_temperature":
        return StateTemperature(cfg["low"], cfg["high"])
    if kind == "iron_subgoal":
        return IronSubgoal()
    if kind == "iron_subgoal_search":
        return IronSubgoalSearch()
    raise ValueError(f"unknown rule {kind!r}")
