"""Environment adapter and decoder checks against the pinned Craftax source."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from craftax.craftax.constants import Achievement, Action, BlockType
from clat.env import (
    ACTION_IDS, ACTION_NAMES, CENTER, GOALS, N_COLS, N_ROWS, OBS_SIZE, CraftaxAdapter,
    _env_fns, decode_observation, obs_hash,
)
from clat.prompts import student_prompt, teacher_observation_message


def render(state):
    env, params, _, _ = _env_fns()
    return np.asarray(env.get_obs(state))


@pytest.fixture(scope="module")
def adapter():
    return CraftaxAdapter("make_wood_pickaxe", map_seed=11, env_seed=12, max_steps=500)


def test_constants_and_action_enum():
    assert OBS_SIZE == 8268
    assert len(ACTION_NAMES) == 43 and len(set(ACTION_NAMES)) == 43
    for a in Action:
        assert ACTION_IDS[a.name] == a.value and ACTION_NAMES[a.value] == a.name
    assert len(Achievement) == 67
    assert {g: a for g, (_, a) in GOALS.items()} == {
        "place_table": Achievement.PLACE_TABLE.value, "make_wood_pickaxe": Achievement.MAKE_WOOD_PICKAXE.value,
        "collect_stone": Achievement.COLLECT_STONE.value, "make_stone_pickaxe": Achievement.MAKE_STONE_PICKAXE.value,
        "collect_iron": Achievement.COLLECT_IRON.value}


def test_movement_directions_match_map_orientation():
    """LEFT must move west (column -1), UP north (row -1) in the decoded map frame."""
    moved = {}
    for name in ["LEFT", "RIGHT", "UP", "DOWN"]:
        for seed in range(3, 30):  # find a map where the first such step is not blocked
            a = CraftaxAdapter("place_table", seed, 6)
            before = np.asarray(a.state.player_position).copy()
            a.step(ACTION_IDS[name])
            assert decode_observation(a.obs).facing == {"LEFT": "west", "RIGHT": "east", "UP": "north", "DOWN": "south"}[name]
            d = tuple(int(x) for x in np.asarray(a.state.player_position) - before)
            if d != (0, 0):
                moved[name] = d
                break
    assert moved == {"LEFT": (0, -1), "RIGHT": (0, 1), "UP": (-1, 0), "DOWN": (1, 0)}


def test_decoder_matches_privileged_state():
    """Decoded inventory, vitals, direction and lit blocks equal the true state after random play."""
    a = CraftaxAdapter("collect_stone", 21, 22, max_steps=10_000)
    rng = np.random.default_rng(0)
    for t in range(150):
        if a.done:
            break
        a.step(int(rng.integers(0, 43)))
        if t % 15:
            continue
        s, v = a.state, decode_observation(a.obs)
        inv = s.inventory
        assert v.resources == {k: int(getattr(inv, k)) for k in v.resources}
        assert v.supplies == {"saplings": int(inv.sapling), "torches": int(inv.torches), "arrows": int(inv.arrows)}
        assert v.health == int(s.player_health) and v.food == int(s.player_food)
        assert v.drink == int(s.player_drink) and v.energy == int(s.player_energy)
        assert v.facing == ["west", "east", "north", "south"][int(s.player_direction) - 1]
        assert v.floor == int(s.player_level)
        lvl = int(s.player_level)
        pos = np.asarray(s.player_position)
        under = BlockType(int(s.map[lvl][pos[0], pos[1]])).name
        if v.lit[CENTER[0]][CENTER[1]]:
            assert v.blocks[CENTER[0]][CENTER[1]] == under
        for r in range(N_ROWS):
            for c in range(N_COLS):
                y, x = pos[0] + r - CENTER[0], pos[1] + c - CENTER[1]
                if v.lit[r][c] and 0 <= y < s.map.shape[1] and 0 <= x < s.map.shape[2]:
                    assert v.blocks[r][c] == BlockType(int(s.map[lvl][y, x])).name


def test_decoder_equipment_potions_books_and_spells():
    a = CraftaxAdapter("collect_iron", 3, 4)
    s = a.state
    inv = s.inventory
    s = s.replace(
        inventory=inv.replace(pickaxe=jnp.asarray(2, inv.pickaxe.dtype), sword=jnp.asarray(4, inv.sword.dtype),
                              bow=jnp.asarray(1, inv.bow.dtype), books=jnp.asarray(2, inv.books.dtype),
                              torches=jnp.asarray(17, inv.torches.dtype), arrows=jnp.asarray(5, inv.arrows.dtype),
                              potions=jnp.asarray([0, 3, 0, 9, 1, 0], inv.potions.dtype),
                              armour=jnp.asarray([1, 2, 0, 1], inv.armour.dtype)),
        sword_enchantment=jnp.asarray(2, s.sword_enchantment.dtype),
        armour_enchantments=jnp.asarray([1, 0, 2, 0], s.armour_enchantments.dtype),
        learned_spells=jnp.asarray([True, False]), player_xp=jnp.asarray(3, s.player_xp.dtype))
    v = decode_observation(render(s))
    assert (v.pickaxe, v.sword, v.bow, v.books) == ("stone", "diamond", True, 2)
    assert v.supplies["torches"] == 17 and v.supplies["arrows"] == 5
    assert v.potions == {"red": 0, "green": 3, "blue": 0, "pink": 9, "cyan": 1, "yellow": 0}
    assert v.armour == {"helmet": "iron", "chestplate": "diamond", "leggings": "none", "boots": "iron"}
    assert v.sword_enchantment == "ice" and v.armour_enchantments["helmet"] == "fire"
    assert v.armour_enchantments["leggings"] == "ice"
    assert v.learned_fireball and not v.learned_iceball and v.xp == 3


def _visible_offsets(state):
    pos = np.asarray(state.player_position)
    return pos, int(state.player_level)


def test_hidden_information_does_not_reach_prompts(adapter):
    """Changing world contents outside the view or in a dark cell leaves both prompts unchanged;
    changing a lit visible cell changes them (sensitivity control)."""
    s = adapter.state
    pos, lvl = _visible_offsets(s)
    base = render(s)
    p0, t0 = student_prompt(base, "Collect stone."), teacher_observation_message(base)

    # 1) outside the 9x11 view
    far = (pos[0] + 20) % s.map.shape[1], (pos[1] + 20) % s.map.shape[2]
    s1 = s.replace(map=s.map.at[lvl, far[0], far[1]].set(BlockType.DIAMOND.value))
    o1 = render(s1)
    assert obs_hash(o1) == obs_hash(base)
    assert student_prompt(o1, "Collect stone.") == p0 and teacher_observation_message(o1) == t0

    # 2) a visible cell made dark, then its contents changed
    cell = (pos[0] - 2, pos[1] + 3)
    dark = s.replace(light_map=s.light_map.at[lvl, cell[0], cell[1]].set(0.0))
    od = render(dark)
    vd = decode_observation(od)
    r, c = CENTER[0] - 2, CENTER[1] + 3
    assert vd.blocks[r][c] is None and not vd.lit[r][c]
    rows = student_prompt(od, "x").split("\n")
    map_rows = rows[rows.index(next(l for l in rows if l.startswith("Local map"))) + 1:][:N_ROWS]
    assert map_rows[r][c] == "?"
    dark2 = dark.replace(map=dark.map.at[lvl, cell[0], cell[1]].set(BlockType.DIAMOND.value),
                         item_map=dark.item_map.at[lvl, cell[0], cell[1]].set(1))
    od2 = render(dark2)
    assert obs_hash(od2) == obs_hash(od)
    assert student_prompt(od2, "Collect stone.") == student_prompt(od, "Collect stone.")

    # 3) a hostile mob moved into the dark cell is invisible
    mm = dark.melee_mobs
    mob_dark = dark.replace(melee_mobs=mm.replace(
        position=mm.position.at[lvl, 0].set(jnp.array(cell, dtype=mm.position.dtype)),
        mask=mm.mask.at[lvl, 0].set(True), type_id=mm.type_id.at[lvl, 0].set(0)))
    assert obs_hash(render(mob_dark)) == obs_hash(od)
    # ... but visible once the cell is lit
    mob_lit = s.replace(melee_mobs=mob_dark.melee_mobs)
    v_lit = decode_observation(render(mob_lit))
    assert any(e.name == "zombie" and (e.row, e.col) == (r, c) for e in v_lit.creatures)

    # 4) sensitivity: a lit visible cell change must change the prompt
    s4 = s.replace(map=s.map.at[lvl, pos[0] + 1, pos[1] + 1].set(BlockType.DIAMOND.value),
                   light_map=s.light_map.at[lvl, pos[0] + 1, pos[1] + 1].set(1.0))
    assert student_prompt(render(s4), "Collect stone.") != p0


def test_full_darkness_renders_unknown_cells(adapter):
    s = adapter.state
    lvl = int(s.player_level)
    dark = s.replace(light_map=s.light_map.at[lvl].set(0.0))
    v = decode_observation(render(dark))
    assert all(b is None for row in v.blocks for b in row)
    assert v.items == [] and v.creatures == [] and v.projectiles == []
    p = student_prompt(render(dark), "x")
    assert "99 of 99 cells are dark" in p and "standing on an unlit cell" in p
    assert v.health == int(s.player_health)  # HUD stays available in darkness


def test_reset_and_step_are_reproducible():
    rng = np.random.default_rng(1)
    acts = rng.integers(0, 43, size=60)
    runs = []
    for _ in range(2):
        a = CraftaxAdapter("collect_iron", 33, 34, max_steps=10_000)
        hs = [obs_hash(a.obs)]
        for x in acts:
            if a.done:
                break
            hs.append(obs_hash(a.step(int(x)).obs))
        runs.append(hs)
    assert runs[0] == runs[1]
    assert obs_hash(CraftaxAdapter("collect_iron", 35, 34).obs) != runs[0][0]


def test_truncation_at_step_limit():
    a = CraftaxAdapter("collect_iron", 7, 8, max_steps=3)
    results = [a.step(ACTION_IDS["NOOP"]) for _ in range(3)]
    assert [r.truncated for r in results] == [False, False, True]
    assert not any(r.terminated for r in results) and a.done
    with pytest.raises(RuntimeError):
        a.step(0)


def test_natural_termination_on_death():
    a = CraftaxAdapter("collect_iron", 7, 8, max_steps=500)
    a.state = a.state.replace(player_health=jnp.asarray(0.0, dtype=a.state.player_health.dtype))
    r = a.step(ACTION_IDS["NOOP"])
    assert r.terminated and r.terminated_by == "env" and not r.truncated


def test_goal_termination_and_achievement_counted_once():
    """Give wood, place a table: goal achievement appears once; end_on_goal decides termination."""
    for end_on_goal in (True, False):
        a = CraftaxAdapter("place_table", 9, 10, max_steps=500, end_on_goal=end_on_goal)
        a.state = a.state.replace(inventory=a.state.inventory.replace(wood=jnp.asarray(30, dtype=a.state.inventory.wood.dtype)))
        res = None
        for move in ["LEFT", "RIGHT", "UP", "DOWN"] * 3:
            res = a.step(ACTION_IDS["PLACE_TABLE"])
            if res.goal_reached:
                break
            a.step(ACTION_IDS[move])
        assert res is not None and res.goal_reached and "PLACE_TABLE" in res.new_achievements
        assert res.terminated == end_on_goal and (res.terminated_by == "goal") == end_on_goal
        if not end_on_goal:
            r2 = a.step(ACTION_IDS["PLACE_TABLE"])  # a second table: no new unlock, no new goal event
            assert "PLACE_TABLE" not in r2.new_achievements and not r2.goal_reached
            assert a.unlocked_achievements().count("PLACE_TABLE") == 1


def test_invalid_action_id_rejected():
    a = CraftaxAdapter("place_table", 1, 2)
    with pytest.raises(ValueError):
        a.step(43)
