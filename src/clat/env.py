"""Full Craftax (Craftax-Symbolic-v1) adapter and symbolic-observation decoder.

The decoder reads ONLY the flat symbolic observation vector produced by
``craftax.craftax.renderer.render_craftax_symbolic`` (pinned commit d8499d3).
Layout of that vector (8268 float32 values):

    per cell of the 9x11 local view, row-major:
        37 block one-hot | 5 item one-hot | 40 mob/projectile flags | 1 light flag
        (block/item/mob parts are multiplied by the light flag, so dark cells are all zero)
    16 inventory values, 6 potions, 9 intrinsics, 4 direction one-hot,
    4 armour, 4 armour enchantments, 8 special values

Privileged ``EnvState`` is used by the adapter only for evaluator bookkeeping
(achievements, termination, effect flags). It never enters ``ObsView``.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from craftax.craftax.constants import (
    OBS_DIM,
    Achievement,
    Action,
    BlockType,
    ItemType,
)

N_ROWS, N_COLS = OBS_DIM  # 9 rows (north-south) x 11 columns (west-east)
CENTER = (N_ROWS // 2, N_COLS // 2)  # player position in the local view
N_BLOCK = len(BlockType)  # 37
N_ITEM = len(ItemType)  # 5
N_MOB = 5 * 8  # 5 classes x 8 types
CELL = N_BLOCK + N_ITEM + N_MOB + 1  # 83
MAP_SIZE = N_ROWS * N_COLS * CELL  # 8217
N_INV, N_POTION, N_INTR, N_DIR, N_ARMOUR, N_ARMOUR_ENCH, N_SPECIAL = 16, 6, 9, 4, 4, 4, 8
OBS_SIZE = MAP_SIZE + N_INV + N_POTION + N_INTR + N_DIR + N_ARMOUR + N_ARMOUR_ENCH + N_SPECIAL

ACTION_NAMES: list[str] = [a.name for a in Action]  # index == Action value
ACTION_IDS: dict[str, int] = {a.name: a.value for a in Action}
NOOP_ID = Action.NOOP.value
ACHIEVEMENT_NAMES: dict[int, str] = {a.value: a.name for a in Achievement}
N_ACHIEVEMENTS = len(Achievement)

# Five assignment goals -> (instruction text, Achievement id)
GOALS: dict[str, tuple[str, int]] = {
    "place_table": ("Place a crafting table.", Achievement.PLACE_TABLE.value),
    "make_wood_pickaxe": ("Make a wooden pickaxe.", Achievement.MAKE_WOOD_PICKAXE.value),
    "collect_stone": ("Collect stone.", Achievement.COLLECT_STONE.value),
    "make_stone_pickaxe": ("Make a stone pickaxe.", Achievement.MAKE_STONE_PICKAXE.value),
    "collect_iron": ("Collect iron.", Achievement.COLLECT_IRON.value),
}

# One map character per block type; '?' = unlit/unknown cell, '@' = player.
BLOCK_CHARS = {
    "INVALID": "!", "OUT_OF_BOUNDS": "X", "GRASS": ".", "WATER": "~", "STONE": "S",
    "TREE": "T", "WOOD": "w", "PATH": "_", "COAL": "c", "IRON": "i", "DIAMOND": "D",
    "CRAFTING_TABLE": "B", "FURNACE": "F", "SAND": ":", "LAVA": "%", "PLANT": "p",
    "RIPE_PLANT": "P", "WALL": "#", "DARKNESS": "-", "WALL_MOSS": "=", "STALAGMITE": "^",
    "SAPPHIRE": "s", "RUBY": "r", "CHEST": "H", "FOUNTAIN": "O", "FIRE_GRASS": ",",
    "ICE_GRASS": ";", "GRAVEL": "\"", "FIRE_TREE": "Y", "ICE_SHRUB": "y",
    "ENCHANTMENT_TABLE_FIRE": "E", "ENCHANTMENT_TABLE_ICE": "e", "NECROMANCER": "N",
    "GRAVE": "g", "GRAVE2": "G", "GRAVE3": "q", "NECROMANCER_VULNERABLE": "n",
}
ITEM_CHARS = {"TORCH": "*", "LADDER_DOWN": ">", "LADDER_UP": "<", "LADDER_DOWN_BLOCKED": "x"}
ITEM_NAMES = {"TORCH": "torch", "LADDER_DOWN": "ladder down", "LADDER_UP": "ladder up",
              "LADDER_DOWN_BLOCKED": "blocked ladder down"}
# mob class index (renderer order) -> (map char, type names); names follow render_craftax_text
MOB_CLASSES = [
    ("m", ["zombie", "gnome warrior", "orc soldier", "lizard", "knight", "troll", "pigman", "frost troll"]),
    ("a", ["cow", "bat", "snail", "passive mob 3", "passive mob 4", "passive mob 5", "passive mob 6", "passive mob 7"]),
    ("k", ["skeleton", "gnome archer", "orc mage", "kobold", "archer", "deep thing", "fire elemental", "ice elemental"]),
    ("+", ["arrow", "dagger", "fireball", "iceball", "arrow", "slimeball", "fireball", "iceball"]),
    ("o", ["your arrow", "your dagger", "your fireball", "your iceball", "your arrow", "your slimeball", "your fireball", "your iceball"]),
]
MOB_CLASS_LABEL = ["hostile melee creature", "passive creature", "hostile ranged creature",
                   "enemy projectile", "your projectile"]
UNKNOWN_CHAR = "?"
PLAYER_CHAR = "@"
DIRECTION_NAMES = ["west", "east", "north", "south"]  # one_hot(player_direction - 1)
TOOL_LEVELS = ["none", "wood", "stone", "iron", "diamond"]
ARMOUR_LEVELS = ["none", "iron", "diamond"]
ARMOUR_SLOTS = ["helmet", "chestplate", "leggings", "boots"]
ENCHANT_NAMES = {0: "none", 1: "fire", 2: "ice"}
POTION_NAMES = ["red", "green", "blue", "pink", "cyan", "yellow"]
RESOURCE_NAMES = ["wood", "stone", "coal", "iron", "diamond", "sapphire", "ruby"]
SUPPLY_NAMES = ["saplings", "torches", "arrows"]


@dataclass
class Entity:
    kind: str  # "item" | "creature" | "projectile"
    name: str
    row: int
    col: int
    cls: int = -1  # mob class index for creatures/projectiles

    def rel(self) -> str:
        return relative_position(self.row, self.col)


@dataclass
class ObsView:
    """Everything the agent can perceive at one step, decoded from the obs vector."""
    blocks: list[list[str | None]]  # block name per cell, None if unlit
    lit: list[list[bool]]
    items: list[Entity]
    creatures: list[Entity]
    projectiles: list[Entity]
    resources: dict[str, int]
    supplies: dict[str, int]
    books: int
    potions: dict[str, int]
    pickaxe: str
    sword: str
    bow: bool
    sword_enchantment: str
    bow_enchantment: str
    armour: dict[str, str]
    armour_enchantments: dict[str, str]
    health: int
    food: int
    drink: int
    energy: int
    mana: int
    xp: int
    dexterity: int
    strength: int
    intelligence: int
    facing: str
    light_level: float
    sleeping: bool
    resting: bool
    learned_fireball: bool
    learned_iceball: bool
    floor: int
    floor_cleared: bool
    boss_vulnerable: bool
    extras: dict = field(default_factory=dict)


def relative_position(row: int, col: int) -> str:
    dr, dc = row - CENTER[0], col - CENTER[1]
    parts = []
    if dr:
        parts.append(f"{abs(dr)} {'north' if dr < 0 else 'south'}")
    if dc:
        parts.append(f"{abs(dc)} {'west' if dc < 0 else 'east'}")
    return ", ".join(parts) if parts else "at your position"


def _sq(v: float) -> int:
    return int(round((float(v) * 10.0) ** 2))


def decode_observation(obs) -> ObsView:
    """Decode a Craftax-Symbolic-v1 observation vector. Uses nothing but ``obs``."""
    obs = np.asarray(obs, dtype=np.float32).reshape(-1)
    if obs.shape[0] != OBS_SIZE:
        raise ValueError(f"expected {OBS_SIZE} values, got {obs.shape[0]}")
    grid = obs[:MAP_SIZE].reshape(N_ROWS, N_COLS, CELL)
    block_part = grid[..., :N_BLOCK]
    item_part = grid[..., N_BLOCK:N_BLOCK + N_ITEM]
    mob_part = grid[..., N_BLOCK + N_ITEM:N_BLOCK + N_ITEM + N_MOB]
    light = grid[..., -1] > 0.5

    blocks: list[list[str | None]] = []
    items, creatures, projectiles = [], [], []
    for r in range(N_ROWS):
        row = []
        for c in range(N_COLS):
            if not light[r, c]:
                row.append(None)
                continue
            row.append(BlockType(int(block_part[r, c].argmax())).name)
            it = int(item_part[r, c].argmax())
            if it != ItemType.NONE.value and item_part[r, c, it] > 0.5:
                items.append(Entity("item", ITEM_NAMES[ItemType(it).name], r, c))
            for m in np.nonzero(mob_part[r, c] > 0.5)[0]:
                cls, typ = divmod(int(m), 8)
                ent = Entity("projectile" if cls >= 3 else "creature", MOB_CLASSES[cls][1][typ], r, c, cls)
                (projectiles if cls >= 3 else creatures).append(ent)
        blocks.append(row)

    o = MAP_SIZE
    inv = obs[o:o + N_INV]; o += N_INV
    pot = obs[o:o + N_POTION]; o += N_POTION
    intr = obs[o:o + N_INTR]; o += N_INTR
    direction = obs[o:o + N_DIR]; o += N_DIR
    armour = obs[o:o + N_ARMOUR]; o += N_ARMOUR
    arm_ench = obs[o:o + N_ARMOUR_ENCH]; o += N_ARMOUR_ENCH
    special = obs[o:o + N_SPECIAL]

    return ObsView(
        blocks=blocks,
        lit=light.tolist(),
        items=items,
        creatures=creatures,
        projectiles=projectiles,
        resources={n: _sq(inv[i]) for i, n in enumerate(RESOURCE_NAMES)},
        supplies={n: _sq(inv[7 + i]) for i, n in enumerate(SUPPLY_NAMES)},
        books=int(round(inv[10] * 2)),
        pickaxe=TOOL_LEVELS[int(round(inv[11] * 4))],
        sword=TOOL_LEVELS[int(round(inv[12] * 4))],
        sword_enchantment=ENCHANT_NAMES.get(int(round(inv[13])), str(int(round(inv[13])))),
        bow_enchantment=ENCHANT_NAMES.get(int(round(inv[14])), str(int(round(inv[14])))),
        bow=bool(round(inv[15])),
        potions={n: _sq(pot[i]) for i, n in enumerate(POTION_NAMES)},
        armour={s: ARMOUR_LEVELS[int(round(armour[i] * 2))] for i, s in enumerate(ARMOUR_SLOTS)},
        armour_enchantments={s: ENCHANT_NAMES.get(int(round(arm_ench[i])), str(int(round(arm_ench[i]))))
                             for i, s in enumerate(ARMOUR_SLOTS)},
        health=int(round(intr[0] * 10)), food=int(round(intr[1] * 10)),
        drink=int(round(intr[2] * 10)), energy=int(round(intr[3] * 10)),
        mana=int(round(intr[4] * 10)), xp=int(round(intr[5] * 10)),
        dexterity=int(round(intr[6] * 10)), strength=int(round(intr[7] * 10)),
        intelligence=int(round(intr[8] * 10)),
        facing=DIRECTION_NAMES[int(direction.argmax())] if direction.max() > 0.5 else "unknown",
        light_level=float(special[0]),
        sleeping=bool(special[1] > 0.5), resting=bool(special[2] > 0.5),
        learned_fireball=bool(special[3] > 0.5), learned_iceball=bool(special[4] > 0.5),
        floor=int(round(special[5] * 10)),
        floor_cleared=bool(special[6] > 0.5), boss_vulnerable=bool(special[7] > 0.5),
    )


def obs_hash(obs) -> str:
    return hashlib.sha256(np.asarray(obs, dtype=np.float32).tobytes()).hexdigest()[:16]


def obs_to_sparse(obs) -> dict:
    a = np.asarray(obs, dtype=np.float32).reshape(-1)
    idx = np.nonzero(a)[0]
    return {"size": int(a.shape[0]), "idx": idx.tolist(), "val": a[idx].tolist()}


def obs_from_sparse(d: dict) -> np.ndarray:
    a = np.zeros(d["size"], dtype=np.float32)
    a[np.asarray(d["idx"], dtype=np.int64)] = np.asarray(d["val"], dtype=np.float32)
    return a


# --------------------------------------------------------------------------- adapter

@lru_cache(maxsize=1)
def _env_fns():
    import jax
    from craftax.craftax_env import make_craftax_env_from_name

    env = make_craftax_env_from_name("Craftax-Symbolic-v1", auto_reset=False)
    params = env.default_params
    return env, params, jax.jit(env.reset), jax.jit(env.step)


@dataclass
class StepResult:
    obs: np.ndarray
    reward_env: float
    new_achievements: list[str]
    terminated: bool  # natural Craftax termination (death / boss) or assigned goal reached
    truncated: bool  # project step limit
    terminated_by: str | None  # "env" | "goal" | None
    goal_reached: bool
    state_changed: bool  # evaluator-only: did position/direction/inventory/map change?


class CraftaxAdapter:
    """One sequential Craftax-Symbolic-v1 episode with project termination rules.

    Termination protocol (shared by every experiment):
      * natural Craftax termination (health <= 0 or necromancer defeated) -> terminated
      * assigned goal achievement unlocked and ``end_on_goal`` -> terminated
      * ``max_steps`` executed actions -> truncated (time limit; bootstrappable)
    PRNG: reset key = PRNGKey(map_seed); step t key = fold_in(PRNGKey(env_seed), t).
    Given (map_seed, env_seed, action sequence) the episode is fully reproducible.
    """

    def __init__(self, goal: str, map_seed: int, env_seed: int, max_steps: int = 500,
                 end_on_goal: bool = True):
        import jax

        if goal not in GOALS:
            raise KeyError(goal)
        self.goal = goal
        self.goal_text, self.goal_achievement = GOALS[goal]
        self.map_seed, self.env_seed = int(map_seed), int(env_seed)
        self.max_steps, self.end_on_goal = int(max_steps), bool(end_on_goal)
        self._jax = jax
        self.env, self.params, self._reset, self._step = _env_fns()
        self.reset()

    def reset(self) -> np.ndarray:
        jax = self._jax
        obs, self.state = self._reset(jax.random.PRNGKey(self.map_seed), self.params)
        self._step_key = jax.random.PRNGKey(self.env_seed)
        self.t = 0
        self.done = False
        self.unlocked = np.zeros(N_ACHIEVEMENTS, dtype=bool)
        self.goal_reached = False
        self.obs = np.asarray(obs)
        return self.obs

    def _snapshot(self):
        s = self.state
        lvl = int(s.player_level)
        return (np.asarray(s.player_position).tobytes(), int(s.player_direction), lvl,
                np.asarray(s.map[lvl]).tobytes(), np.asarray(s.item_map[lvl]).tobytes(),
                str(self._jax.tree_util.tree_map(lambda x: np.asarray(x).tolist(), s.inventory)))

    def step(self, action_id: int) -> StepResult:
        if self.done:
            raise RuntimeError("episode already finished; reset() first")
        if not (0 <= int(action_id) < len(ACTION_NAMES)):
            raise ValueError(f"action id {action_id} outside the Craftax enum")
        jax = self._jax
        before_ach = np.asarray(self.state.achievements).astype(bool)
        before = self._snapshot()
        key = jax.random.fold_in(self._step_key, self.t)
        obs, self.state, reward, done, _info = self._step(key, self.state, int(action_id), self.params)
        self.t += 1
        after_ach = np.asarray(self.state.achievements).astype(bool)
        new = np.nonzero(after_ach & ~before_ach)[0]
        self.unlocked |= after_ach
        goal_now = bool(after_ach[self.goal_achievement]) and not self.goal_reached
        self.goal_reached |= goal_now
        env_term = bool(done)
        goal_term = self.end_on_goal and self.goal_reached
        terminated = env_term or goal_term
        truncated = (not terminated) and self.t >= self.max_steps
        self.done = terminated or truncated
        self.obs = np.asarray(obs)
        return StepResult(
            obs=self.obs,
            reward_env=float(reward),
            new_achievements=[ACHIEVEMENT_NAMES[int(i)] for i in new],
            terminated=terminated,
            truncated=truncated,
            terminated_by=("env" if env_term else "goal") if terminated else None,
            goal_reached=goal_now,
            state_changed=before != self._snapshot(),
        )

    def position(self) -> tuple[int, int, int]:
        """(row, column, floor) of the player in the simulator's map. Evaluator-side: used to record
        where an episode went and to align the explored map of the follow-up rules; never rendered."""
        p = np.asarray(self.state.player_position)
        return int(p[0]), int(p[1]), int(self.state.player_level)

    def unlocked_achievements(self) -> list[str]:
        return [ACHIEVEMENT_NAMES[int(i)] for i in np.nonzero(self.unlocked)[0]]


def vitals(view: ObsView) -> dict:
    """Health and the three needs as the agent's prompt shows them, plus whether a hostile creature
    (zombie or skeleton) is within 2 cells. Used to record why episodes end; not shown to the agent."""
    r0, c0 = CENTER
    hostile = any(e.cls in (0, 2) and max(abs(e.row - r0), abs(e.col - c0)) <= 2 for e in view.creatures)
    return {"health": view.health, "food": view.food, "drink": view.drink, "energy": view.energy, "hostile_near": hostile}
