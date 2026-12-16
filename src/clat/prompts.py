"""Shared observation text, teacher/student prompt formatters and strict response parsing.

Both formatters render the SAME ``describe_observation(view)`` text, so the teacher
never receives map/inventory information that the student does not. The only
configurable difference is teacher history (``history_len`` previous turns), which is
recorded in episode metadata and is 0 (current observation only) by default.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

from craftax.craftax.constants import SOLID_BLOCKS, BlockType

from .env import (
    ACHIEVEMENT_NAMES, ACTION_IDS, ACTION_NAMES, BLOCK_CHARS, CENTER, GOALS, ITEM_CHARS,
    MOB_CLASS_LABEL, MOB_CLASSES, N_COLS, N_ROWS, NOOP_ID, PLAYER_CHAR, UNKNOWN_CHAR,
    ObsView, TOOL_LEVELS, decode_observation, relative_position,
)

PROMPT_DIR = Path(__file__).resolve().parents[2] / "prompts"
# v2: "Surroundings" lines; v3: adds what DO would do on the faced cell and the "Possible now" line.
# A checkpoint must be run with the observation text it was trained on: set CLAT_STUDENT_PROMPT=student-v2
# for models trained on the first (340-episode) dataset.
STUDENT_PROMPT_VERSION = os.environ.get("CLAT_STUDENT_PROMPT", "student-v3")
if STUDENT_PROMPT_VERSION not in ("student-v2", "student-v3", "student-v4"):
    raise ValueError(f"unknown CLAT_STUDENT_PROMPT {STUDENT_PROMPT_VERSION!r}")
_V3 = STUDENT_PROMPT_VERSION != "student-v2"
TEACHER_PROMPT_VERSION = "balrog-style-craftax-adaptation-v1"

RESPONSE_FORMAT = (
    "Explain your next move in English, then give exactly one Craftax action.\n"
    "Use this format:\n"
    "<reasoning>your reason for this move</reasoning>\n"
    "<action>ACTION_NAME</action>"
)

ACTION_DESCRIPTIONS = {
    "NOOP": "do nothing",
    "LEFT": "move west (or turn to face west if blocked)",
    "RIGHT": "move east (or turn to face east if blocked)",
    "UP": "move north (or turn to face north if blocked)",
    "DOWN": "move south (or turn to face south if blocked)",
    "DO": "interact with the facing cell: collect material, attack a creature, drink water, eat",
    "SLEEP": "sleep when energy is low",
    "PLACE_STONE": "place stone in front of you",
    "PLACE_TABLE": "place a crafting table in front of you (needs wood)",
    "PLACE_FURNACE": "place a furnace in front of you (needs stone, near a table)",
    "PLACE_PLANT": "place a sapling on grass in front of you",
    "MAKE_WOOD_PICKAXE": "craft a wooden pickaxe (near a table, needs wood)",
    "MAKE_STONE_PICKAXE": "craft a stone pickaxe (near a table, needs wood and stone)",
    "MAKE_IRON_PICKAXE": "craft an iron pickaxe (near table and furnace)",
    "MAKE_WOOD_SWORD": "craft a wooden sword (near a table)",
    "MAKE_STONE_SWORD": "craft a stone sword (near a table)",
    "MAKE_IRON_SWORD": "craft an iron sword (near table and furnace)",
    "REST": "rest to recover",
    "DESCEND": "go down a ladder you are standing on",
    "ASCEND": "go up a ladder you are standing on",
    "MAKE_DIAMOND_PICKAXE": "craft a diamond pickaxe",
    "MAKE_DIAMOND_SWORD": "craft a diamond sword",
    "MAKE_IRON_ARMOUR": "craft iron armour",
    "MAKE_DIAMOND_ARMOUR": "craft diamond armour",
    "SHOOT_ARROW": "shoot an arrow with a bow",
    "MAKE_ARROW": "craft arrows",
    "CAST_FIREBALL": "cast a learned fireball spell",
    "CAST_ICEBALL": "cast a learned iceball spell",
    "PLACE_TORCH": "place a torch in front of you",
    "DRINK_POTION_RED": "drink a red potion",
    "DRINK_POTION_GREEN": "drink a green potion",
    "DRINK_POTION_BLUE": "drink a blue potion",
    "DRINK_POTION_PINK": "drink a pink potion",
    "DRINK_POTION_CYAN": "drink a cyan potion",
    "DRINK_POTION_YELLOW": "drink a yellow potion",
    "READ_BOOK": "read a book to learn a spell",
    "ENCHANT_SWORD": "enchant your sword at an enchantment table",
    "ENCHANT_ARMOUR": "enchant your armour at an enchantment table",
    "MAKE_TORCH": "craft torches",
    "LEVEL_UP_DEXTERITY": "spend XP on dexterity",
    "LEVEL_UP_STRENGTH": "spend XP on strength",
    "LEVEL_UP_INTELLIGENCE": "spend XP on intelligence",
    "ENCHANT_BOW": "enchant your bow at an enchantment table",
}
assert set(ACTION_DESCRIPTIONS) == set(ACTION_NAMES), "descriptions must cover the 43 Craftax actions"


def _block_label(name: str) -> str:
    return name.lower().replace("_", " ")


def render_map(view: ObsView) -> tuple[list[str], dict[str, str]]:
    """Return map rows and {char: label} for the legend. Priority: creature > item > block."""
    grid = [[UNKNOWN_CHAR] * N_COLS for _ in range(N_ROWS)]
    legend: dict[str, str] = {}
    for r in range(N_ROWS):
        for c in range(N_COLS):
            b = view.blocks[r][c]
            if b is not None:
                grid[r][c] = BLOCK_CHARS[b]
                legend[BLOCK_CHARS[b]] = _block_label(b)
    item_char = ITEM_CHARS
    for it in view.items:
        key = {"torch": "TORCH", "ladder down": "LADDER_DOWN", "ladder up": "LADDER_UP",
               "blocked ladder down": "LADDER_DOWN_BLOCKED"}[it.name]
        if (it.row, it.col) != CENTER:
            grid[it.row][it.col] = item_char[key]
        legend[item_char[key]] = it.name
    for ent in view.creatures + view.projectiles:
        ch = MOB_CLASSES[ent.cls][0]
        if (ent.row, ent.col) != CENTER:
            grid[ent.row][ent.col] = ch
        legend[ch] = MOB_CLASS_LABEL[ent.cls]
    grid[CENTER[0]][CENTER[1]] = PLAYER_CHAR
    return ["".join(row) for row in grid], legend


_FACING_DELTA = {"west": (0, -1), "east": (0, 1), "north": (-1, 0), "south": (1, 0)}
_OPEN_GROUND = {"GRASS", "SAND", "PATH"}
_SOLID = {BlockType(v).name for v in SOLID_BLOCKS} | {"OUT_OF_BOUNDS", "INVALID"}
_MINE_NEEDS = {"STONE": 1, "COAL": 1, "IRON": 2, "DIAMOND": 3, "SAPPHIRE": 4, "RUBY": 4}  # minimum pickaxe level
_TERRAIN = {"GRASS", "SAND", "PATH", "DARKNESS", "OUT_OF_BOUNDS", "INVALID", "FIRE_GRASS", "ICE_GRASS", "GRAVEL"}


def _cell_text(view: ObsView, r: int, c: int) -> str:
    if not (0 <= r < N_ROWS and 0 <= c < N_COLS) or view.blocks[r][c] is None:
        return "not visible"
    txt = _block_label(view.blocks[r][c])
    here = [e.name for e in view.items + view.creatures + view.projectiles if (e.row, e.col) == (r, c)]
    return txt + (" with " + " and ".join(here) if here else "")


def describe_surroundings(view: ObsView) -> list[str]:
    """Plain-language restatement of the local map: the faced cell, the four neighbours and the
    nearest visible cell of every non-terrain block type. It is computed from ``view`` only, so
    it contains nothing the map does not already show; teacher and student both receive it."""
    r0, c0 = CENTER
    lines = ["Surroundings (read from the map above):"]
    front = None
    if view.facing in _FACING_DELTA:
        dr, dc = _FACING_DELTA[view.facing]
        fr, fc = r0 + dr, c0 + dc
        front = view.blocks[fr][fc] if 0 <= fr < N_ROWS and 0 <= fc < N_COLS else None
        need = _MINE_NEEDS.get(front)
        note = ""
        if front == "TREE":
            note = " (DO collects wood)"
        elif need is not None:  # game rule: stone needs any pickaxe, iron a stone pickaxe, ...
            have = TOOL_LEVELS.index(view.pickaxe)
            note = " (DO mines it)" if have >= need else                 f" (DO does nothing here: mining it needs a {TOOL_LEVELS[need]} pickaxe, yours is {view.pickaxe})"
        elif front in _OPEN_GROUND and not any((e.row, e.col) == (fr, fc) for e in view.creatures):
            note = (" (open ground: DO gives no wood, stone or ore here, at most a sapling)" if front == "GRASS"
                    else " (open ground: DO does nothing here)")
        lines.append(f"  In front of you ({view.facing}): {_cell_text(view, fr, fc)}{note if _V3 else ''}.")
    lines.append("  Next to you: " + ", ".join(f"{n} {_cell_text(view, r0 + dr, c0 + dc)}"
                                               for n, (dr, dc) in (("north", (-1, 0)), ("east", (0, 1)),
                                                                   ("south", (1, 0)), ("west", (0, -1)))) + ".")
    best: dict[str, tuple[int, int, int]] = {}
    for r in range(N_ROWS):
        for c in range(N_COLS):
            b = view.blocks[r][c]
            if b is None or b in _TERRAIN or (r, c) == CENTER:
                continue
            d = (abs(r - r0) + abs(c - c0), r, c)
            if b not in best or d < best[b]:
                best[b] = d
    near = "; ".join(f"{_block_label(b)} {relative_position(r, c)}"
                     for b, (_, r, c) in sorted(best.items(), key=lambda kv: kv[1]))
    lines.append("  Nearest visible: " + (near if near else "nothing but open ground") + ".")
    if not _V3:
        return lines
    # craft/place preconditions, exactly as in the game code (table within the 3x3 block around the player)
    table = any(view.blocks[r][c] == "CRAFTING_TABLE" for r in range(r0 - 1, r0 + 2) for c in range(c0 - 1, c0 + 2))
    wood, stone, pick = view.resources["wood"], view.resources["stone"], TOOL_LEVELS.index(view.pickaxe)

    def verdict(*missing):
        miss = [m for m in missing if m]
        return "yes" if not miss else "no (" + ", ".join(miss) + ")"

    # game rule: a block can be placed on any non-solid cell without an item (constants.SOLID_BLOCKS)
    can_place = front is not None and front not in _SOLID and not any(
        (it.row - r0, it.col - c0) == _FACING_DELTA.get(view.facing) for it in view.items)
    # Craftax place_block also rejects is_in_mob. Preserve older checkpoint inputs.
    if STUDENT_PROMPT_VERSION == "student-v4":
        can_place = can_place and not any(
            (e.row - r0, e.col - c0) == _FACING_DELTA.get(view.facing) for e in view.creatures)
    no_table = "" if table else "no crafting table next to you"
    lines.append("  Possible now: PLACE_TABLE " + verdict(
        f"wood {wood} of 2" if wood < 2 else "", "" if can_place else "the cell in front is not free")
        + "; MAKE_WOOD_PICKAXE " + verdict("you already have a pickaxe" if pick >= 1 else "",
                                           "wood 0 of 1" if wood < 1 else "", no_table)
        + "; MAKE_STONE_PICKAXE " + verdict("you already have one" if pick >= 2 else "", "wood 0 of 1" if wood < 1 else "",
                                            "stone 0 of 1" if stone < 1 else "", no_table) + ".")
    return lines


def describe_observation(view: ObsView) -> str:
    rows, legend = render_map(view)
    under = view.blocks[CENTER[0]][CENTER[1]]
    under_txt = _block_label(under) if under is not None else "an unlit cell"
    under_items = [it.name for it in view.items if (it.row, it.col) == CENTER]
    if under_items:
        under_txt += " with " + " and ".join(under_items)
    used = {ch for row in rows for ch in row}
    parts = [f"{PLAYER_CHAR} = you, standing on {under_txt}"]
    for ch, label in legend.items():
        if ch in used and ch != PLAYER_CHAR:
            parts.append(f"{ch} = {label}")
    if UNKNOWN_CHAR in used:
        parts.append(f"{UNKNOWN_CHAR} = dark, not visible")

    def ents(lst):
        return "; ".join(f"{e.name} ({e.rel()})" for e in lst) if lst else "none"

    n_dark = sum(not x for row in view.lit for x in row)
    light_txt = "All cells are lit." if n_dark == 0 else f"{n_dark} of {N_ROWS * N_COLS} cells are dark."
    potions = ", ".join(f"{k} {v}" for k, v in view.potions.items())
    equip = []
    equip.append(f"pickaxe {view.pickaxe}, sword {view.sword}")
    equip.append(f"bow {'yes' if view.bow else 'no'}")
    equip.append("armour " + ", ".join(f"{s} {lvl}" for s, lvl in view.armour.items()))
    ench = (f"Enchantments: sword {view.sword_enchantment}, bow {view.bow_enchantment}, armour "
            + ", ".join(f"{s} {e}" for s, e in view.armour_enchantments.items()) + ".")
    spells = [s for s, ok in (("fireball", view.learned_fireball), ("iceball", view.learned_iceball)) if ok]
    lines = [
        f"Local map ({N_ROWS} rows by {N_COLS} columns; north is up, east is right):",
        *rows,
        "",
        "Legend: " + "; ".join(parts) + ".",
        f"Visible items: {ents(view.items)}. Visible creatures and projectiles: "
        f"{ents(view.creatures + view.projectiles)}. {light_txt}",
        "",
        *describe_surroundings(view),
        "",
        "Inventory:",
        "  Resources: " + ", ".join(f"{k} {v}" for k, v in view.resources.items()) + ".",
        "  Supplies: " + ", ".join(f"{k} {v}" for k, v in view.supplies.items()) + f", books {view.books}.",
        f"  Potions: {potions}.",
        "  Equipment: " + "; ".join(equip) + ".",
        "  " + ench,
        "",
        "HUD:",
        f"  Health {view.health}, food {view.food}, drink {view.drink}, energy {view.energy}, "
        f"mana {view.mana}, XP {view.xp}.",
        f"  Dexterity {view.dexterity}, strength {view.strength}, intelligence {view.intelligence}. "
        f"Facing {view.facing}.",
        f"  Floor {view.floor}, daylight {view.light_level:.2f}. "
        f"{'Asleep' if view.sleeping else 'Awake'} and {'resting' if view.resting else 'not resting'}.",
        f"  Learned spells: {', '.join(spells) if spells else 'none'}. "
        f"Floor cleared: {'yes' if view.floor_cleared else 'no'}. "
        f"Boss vulnerable: {'yes' if view.boss_vulnerable else 'no'}.",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- student

def student_prompt(obs, goal_text: str) -> str:
    """Compact SLM input. Depends only on the observation vector and the instruction."""
    view = decode_observation(obs)
    return (
        "You are playing Craftax. Choose one action for this turn.\n"
        f"Goal: {goal_text}\n\n"
        f"{describe_observation(view)}\n\n"
        f"{RESPONSE_FORMAT}"
    )


# --------------------------------------------------------------------------- teacher

_WOOD_PICK = ("Collect wood until you have 3 (face a tree, DO).", "PLACE_TABLE on open ground (costs 2 wood).",
              "MAKE_WOOD_PICKAXE while the table is next to you (costs 1 wood).")
_STONE = ("Walk to stone, face it and DO until you have stone.",)
_STONE_PICK = ("Collect wood until you have 6.", *_WOOD_PICK[1:], *_STONE,
               "If no table is next to you, PLACE_TABLE again (2 wood).", "MAKE_STONE_PICKAXE (costs 1 wood and 1 stone).")
_PLANS = {
    "place_table": ("Collect wood until you have 2 (face a tree, DO).", "PLACE_TABLE on open ground."),
    "make_wood_pickaxe": _WOOD_PICK,
    "collect_stone": _WOOD_PICK + _STONE,
    "make_stone_pickaxe": _STONE_PICK,
    "collect_iron": _STONE_PICK + ("Find iron (it lies inside stone areas; dig through stone with DO), face it and DO.",),
}
# Ordered prerequisites of each assignment goal, for the teacher system prompt (v4). Game rules, not a
# map-specific solution: the teacher still has to read the observation to see which step it is on.
GOAL_PLANS = {k: chr(10).join(f"{i + 1}. {t}" for i, t in enumerate(v)) for k, v in _PLANS.items()}


def load_teacher_template(version: str = TEACHER_PROMPT_VERSION) -> str:
    return (PROMPT_DIR / f"{version}.txt").read_text(encoding="utf-8")


def teacher_system_prompt(goal_text: str, template: str | None = None) -> str:
    template = template if template is not None else load_teacher_template()
    actions = ",\n".join(f"{n}: {ACTION_DESCRIPTIONS[n]}" for n in ACTION_NAMES)
    achievements = "\n".join(f"{i + 1}. {ACHIEVEMENT_NAMES[k].replace('_', ' ').title()}"
                             for i, k in enumerate(sorted(ACHIEVEMENT_NAMES)))
    key = next((k for k, (txt, _) in GOALS.items() if txt == goal_text), None)
    return template.format(action_list=actions, achievement_list=achievements, goal=goal_text,
                           response_format=RESPONSE_FORMAT, goal_plan=GOAL_PLANS.get(key, ""))


def teacher_observation_message(obs) -> str:
    return f"Current observation:\n{describe_observation(decode_observation(obs))}\n\n{RESPONSE_FORMAT}"


def teacher_messages(system_prompt: str, history: list[tuple[str, str]], current_user: str,
                     history_len: int) -> list[dict]:
    """BALROG-style chat: system, last ``history_len`` (observation, response) turns, current obs.

    history_len=0 gives the teacher exactly the student's information (current observation only).
    """
    msgs = [{"role": "system", "content": system_prompt}]
    for user, assistant in (history[-history_len:] if history_len > 0 else []):
        msgs.append({"role": "user", "content": user})
        msgs.append({"role": "assistant", "content": assistant})
    msgs.append({"role": "user", "content": current_user})
    return msgs


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- parsing

_STRICT_RE = re.compile(r"\A\s*<reasoning>(.*?)</reasoning>\s*<action>(.*?)</action>\s*\Z", re.S)
_TAGS = ("<reasoning>", "</reasoning>", "<action>", "</action>")


@dataclass
class ParseResult:
    status: str  # ok | missing_tags | duplicate_tags | extra_text | empty_reasoning | invalid_action
    reasoning: str | None
    action_name: str | None  # raw text inside <action>, stripped (may be invalid)
    action_id: int | None  # valid enum id, or None

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def parse_response(text: str) -> ParseResult:
    """Strict: exactly one <reasoning>..</reasoning> then one <action>..</action>, only
    whitespace outside them, non-empty reasoning, action an exact Craftax enum name.
    Nothing is corrected: invalid responses are reported, never repaired."""
    counts = [text.count(t) for t in _TAGS]
    if min(counts) == 0:
        return ParseResult("missing_tags", None, None, None)
    if max(counts) > 1:
        return ParseResult("duplicate_tags", None, None, None)
    m = _STRICT_RE.match(text)
    if m is None:  # wrong order or non-whitespace text outside the tags
        return ParseResult("extra_text", None, None, None)
    reasoning, action = m.group(1).strip(), m.group(2).strip()
    if not reasoning:
        return ParseResult("empty_reasoning", reasoning, action, None)
    if action not in ACTION_IDS:
        return ParseResult("invalid_action", reasoning, action, None)
    return ParseResult("ok", reasoning, action, ACTION_IDS[action])


def executed_action(parsed: ParseResult) -> tuple[int, bool]:
    """Invalid-output policy: invalid response -> NOOP, flagged as fallback."""
    if parsed.ok:
        return parsed.action_id, False
    return NOOP_ID, True
