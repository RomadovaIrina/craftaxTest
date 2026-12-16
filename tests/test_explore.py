"""Explored map, the block the current stage needs, and the frontier rule (experiment 1)."""
import pytest
import torch

from clat.env import ACTION_NAMES, ObsView
from clat.explore import MAP_COLS, MAP_ROWS, ExploredMap, needed_block
from clat.rules import FrontierRule, make_rule

NAMES = {".": "GRASS", "#": "STONE", "~": "WATER", "?": None, "I": "IRON", "T": "TREE", "C": "CRAFTING_TABLE", "L": "LAVA"}
Z = torch.zeros(43)


def grid(rows, wood=0, stone=0, pickaxe="none"):
    assert len(rows) == 9 and all(len(r) == 11 for r in rows)
    blocks = [[NAMES[ch] for ch in row] for row in rows]
    return ObsView(blocks=blocks, lit=[[b is not None for b in r] for r in blocks], items=[], creatures=[], projectiles=[],
                   resources={"wood": wood, "stone": stone, "coal": 0, "iron": 0, "diamond": 0, "sapphire": 0, "ruby": 0},
                   supplies={}, books=0, potions={}, pickaxe=pickaxe, sword="none", bow=False, sword_enchantment="none",
                   bow_enchantment="none", armour={}, armour_enchantments={}, health=9, food=9, drink=9, energy=9, mana=9,
                   xp=0, dexterity=1, strength=1, intelligence=1, facing="north", light_level=1.0, sleeping=False,
                   resting=False, learned_fireball=False, learned_iceball=False, floor=0, floor_cleared=False,
                   boss_vulnerable=False)


GRASS = ["..........."] * 9
RIVER = ["~~~~~~~~~~~"] + ["..........."] * 7 + ["~~~~~~~~~~~"]          # open only to the west and east
IRON_NORTH = [".....I....."] + ["..........."] * 8
STONE_WEST = ["~~~~~~~~~~~"] + ["..........."] * 2 + ["##........."] * 3 + ["..........."] * 2 + ["~~~~~~~~~~~"]
ISLAND = ["..........."] * 3 + ["....~~~....", "....~.~....", "....~~~...."] + ["..........."] * 3
LAVA_EAST = ["~~~~~~~L~~~"] + [".......L..."] * 7 + ["~~~~~~~L~~~"]
IRON_IN_STONE = ["~~~~~~~~~~~"] + ["..........."] * 2 + ["........###", "........#I#", "........###"] + ["..........."] * 2 + ["~~~~~~~~~~~"]
HALF_DARK = ["..........."] * 4 + ["???????????"] * 5


@pytest.mark.parametrize("args, want", [
    (("place_table", 1, 0, 0, False, False), "TREE"), (("place_table", 2, 0, 0, False, False), None),
    (("collect_iron", 0, 0, 0, False, False), "TREE"), (("collect_iron", 3, 0, 0, False, False), None),
    (("collect_iron", 1, 0, 0, False, True), "CRAFTING_TABLE"), (("collect_iron", 1, 0, 1, True, True), "STONE"),
    (("collect_iron", 0, 1, 1, True, True), "TREE"), (("collect_iron", 1, 1, 1, False, True), "CRAFTING_TABLE"),
    (("collect_iron", 1, 1, 1, True, True), None),
    (("collect_iron", 0, 0, 2, False, True), "IRON"), (("make_stone_pickaxe", 0, 0, 2, False, True), None),
    (("collect_stone", 0, 0, 1, False, True), "STONE"), (("make_wood_pickaxe", 0, 0, 1, False, True), None),
    (("make_wood_pickaxe", 0, 0, 0, False, True), "TREE"),
])
def test_needed_block(args, want):
    assert needed_block(*args) == want


def test_map_is_as_large_as_the_craftax_world():
    from clat.env import CraftaxAdapter
    env = CraftaxAdapter("place_table", 90000001, 90500001, max_steps=5)
    assert tuple(env.state.map.shape[-2:]) == (MAP_ROWS, MAP_COLS)


def test_heads_for_the_unexplored_side():
    m = ExploredMap()
    assert m.update((20, 20, 0), grid(RIVER)) == 99
    assert m.update((20, 25, 0), grid(RIVER)) == 45          # five new columns
    assert m.first_step((20, 25, 0), "IRON", weighted=False) == "RIGHT"     # the west is seen, the east is not


def test_goes_back_to_a_block_it_remembers():
    m = ExploredMap()
    m.update((20, 25, 0), grid(IRON_NORTH))
    m.update((26, 25, 0), grid(GRASS))                       # iron is no longer in view
    assert m.knows("IRON") and not m.knows("DIAMOND")
    assert m.first_step((26, 25, 0), "IRON", weighted=False) == "UP"


def test_walks_up_to_a_remembered_block_it_cannot_stand_next_to():
    m = ExploredMap()
    m.update((20, 20, 0), grid(IRON_IN_STONE))
    assert m.first_step((20, 20, 0), "IRON", weighted=False) == "RIGHT"     # to the stone around it
    assert m.first_step((20, 22, 0), "IRON", weighted=False) is None        # as close as open ground gets


def test_weighted_frontier_prefers_stone_borders_only_for_stone_and_iron():
    m = ExploredMap()
    m.update((20, 20, 0), grid(STONE_WEST))
    assert m.first_step((20, 20, 0), "IRON", weighted=False) == "RIGHT"     # nearer edge wins when terrain is equal
    assert m.first_step((20, 20, 0), "IRON", weighted=True) in ("LEFT", "UP")   # towards the frontier beside the stone
    assert m.first_step((20, 20, 0), "TREE", weighted=True) == "RIGHT"


def test_no_route_means_no_bonus_and_hazards_are_never_crossed():
    m = ExploredMap()
    m.update((20, 20, 0), grid(ISLAND))
    assert m.first_step((20, 20, 0), "IRON", weighted=True) is None
    r = FrontierRule(2.0, True)
    s = r.start({}, None)
    r.observe(s, grid(ISLAND, pickaxe="stone"), (20, 20, 0))
    tau, bias = r.decide(s, grid(ISLAND, pickaxe="stone"), "collect_iron", Z, None)
    assert tau == 1.0 and float(bias.abs().sum()) == 0.0
    lava = ExploredMap()
    lava.update((20, 20, 0), grid(LAVA_EAST))
    assert lava.first_step((20, 20, 0), "IRON", weighted=False) == "LEFT"   # the east is nearer but behind lava


def test_new_floor_and_dark_cells():
    m = ExploredMap()
    m.update((2, 5, 0), grid(IRON_NORTH))
    assert m.update((2, 5, 1), grid(HALF_DARK)) == 2 * 11    # four lit rows, two of them off the map; dark cells not written
    assert not m.knows("IRON")                               # floor 0 knowledge is not used on floor 1
    assert m.update((2, 5, 1), grid(HALF_DARK)) == 0         # the same view again reveals nothing


def test_bonus_only_while_the_needed_block_is_out_of_view():
    r = make_rule({"rule": "frontier", "beta": 2.0, "weighted": False})
    assert r.describe() == {"rule": "frontier", "beta": 2.0, "weighted": False}
    s = r.start({}, None)
    seen = grid(IRON_NORTH, pickaxe="stone")
    r.observe(s, seen, (20, 20, 0))
    assert float(r.decide(s, seen, "collect_iron", Z, None)[1].abs().sum()) == 0.0       # iron is in view
    away = grid(RIVER, pickaxe="stone")
    r.observe(s, away, (30, 40, 0))
    tau, bias = r.decide(s, away, "collect_iron", Z, None)
    assert tau == 1.0 and sorted(bias.tolist())[-2:] == [0.0, 2.0]
    assert ACTION_NAMES[int(bias.argmax())] in ("UP", "DOWN", "LEFT", "RIGHT")
    done = grid(RIVER, wood=3)
    r.observe(s, done, (30, 40, 0))
    assert float(r.decide(s, done, "place_table", Z, None)[1].abs().sum()) == 0.0        # nothing to search for


# --------------------------------------------------------------------------- in the real environment

def test_frontier_moves_explore_the_real_world_and_the_map_stays_aligned():
    """A scripted model that always reaches the action point, and a rule that always heads for the
    frontier: the agent must cover ground, and what the map remembers must agree with what later
    views show (this is what checks that positions and views use the same rows and columns)."""
    import torch.nn as nn
    from clat.data import make_manifest
    from clat.runner import run_policy_episodes
    from clat.tokenization import ByteTokenizer

    tok = ByteTokenizer()
    lead = list(b"<reasoning>a</reasoning>\n<action>")

    class Scripted(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1))
            self.cfg = type("C", (), {"n_ctx": 1 << 20})()

        def forward(self, ids, attn=None, **kw):
            B, T = ids.shape
            logits = torch.zeros(B, T, tok.vocab_size)
            for r in range(B):
                sep = int((ids[r] == tok.sep_id).nonzero()[0])
                for t in range(sep, T):
                    logits[r, t, lead[t - sep] if t - sep < len(lead) else tok.eos_id] = 50.0
            return {"logits": logits, "hidden": torch.zeros(B, T, 8), "past": None, "aux": {}}

    class AlwaysExplore(FrontierRule):
        def observe(self, state, view, pos):
            m = state["map"]
            if m.floor == pos[2]:
                r0, c0 = pos[0] - 4, pos[1] - 5
                known = [(m.cells[(r0 + r, c0 + c)], view.blocks[r][c]) for r in range(9) for c in range(11)
                         if view.blocks[r][c] is not None and (r0 + r, c0 + c) in m.cells]
                state.setdefault("agree", []).append(sum(a == b for a, b in known) / max(1, len(known)))
            state.setdefault("new", []).append(m.update(pos, view))
            state["pos"] = pos

        def decide(self, state, view, goal, l, feat):
            bias = torch.zeros(43)
            move = state["map"].first_step(state["pos"], "DIAMOND", self.weighted)
            if move is not None:
                bias[ACTION_NAMES.index(move)] = self.beta
            return 1.0, bias

    rule, states = AlwaysExplore(1000.0, False), []
    start = rule.start
    rule.start = lambda row, env: states.append(start(row, env)) or states[-1]
    rows = make_manifest("synthetic", 1, goals=["collect_iron"], rng_seed=5)
    ep = run_policy_episodes(Scripted(), tok, rows, {"max_steps": 40, "end_on_goal": True},
                             {"max_response_bytes": 128, "temperature": 1.0}, rule=rule)[0]
    steps, st = ep["steps"], states[0]
    assert all(s["slot_status"] == "scored" and s["parse_status"] == "ok" for s in steps)
    moves = [s for s in steps if ACTION_NAMES[s["slot_chosen"]] in ("UP", "DOWN", "LEFT", "RIGHT")]
    assert len(moves) >= 0.8 * len(steps) and sum(s["slot_override"] for s in steps) >= 0.5 * len(steps)
    assert len({tuple(s["pos"]) for s in steps}) >= 0.5 * len(steps)        # it keeps going somewhere new
    assert sum(st["new"][1:]) >= 5 * len({tuple(s["pos"]) for s in steps})  # and new ground keeps coming into view
    assert min(st["agree"]) > 0.9, st["agree"]                              # remembered cells match later views
