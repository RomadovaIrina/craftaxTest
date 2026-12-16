"""Teacher-only dev ablations. Never read rewards, positions or hidden state."""
from .env import CENTER, TOOL_LEVELS, decode_observation
from .prompts import teacher_observation_message, RESPONSE_FORMAT

VERSION = "balrog-style-craftax-adaptation-v8"


def subgoal(view, goal):
    level = TOOL_LEVELS.index(view.pickaxe)
    if goal == "collect_iron" and level >= 2:
        return ("Find iron in stone areas. If iron is visible, approach, face it and DO. "
                "Otherwise explore new ground or dig through stone. Ignore wood and tables.")
    if goal in ("collect_stone", "make_stone_pickaxe", "collect_iron") and level >= 1:
        if goal == "collect_stone" or view.resources["stone"] == 0:
            return "Find stone, face it and DO with your current pickaxe."
        craft = "MAKE_STONE_PICKAXE"
    else:
        craft = "MAKE_WOOD_PICKAXE"
    r,c = CENTER
    near = any(view.blocks[y][x] == "CRAFTING_TABLE" for y in range(r-1,r+2) for x in range(c-1,c+2))
    wood = view.resources["wood"]
    table_goal = goal == "place_table"
    need = 2 if table_goal else (1 if near else 3)
    if wood < need:
        return f"Gather wood until you have {need}. Find a tree, face it and DO."
    if table_goal or not near:
        return "Use PLACE_TABLE when allowed. Otherwise face a free cell first."
    return f"Use {craft} now beside the table."


class Recent:
    """A bounded trace from visible observations only, rebuilt during replay."""
    def __init__(self):
        self.trace = []

    @staticmethod
    def signature(v):
        return (tuple(map(tuple, v.blocks)), v.facing, v.pickaxe, tuple(sorted(v.resources.items())), v.floor)

    def remember(self, view, action):
        self.trace = (self.trace + [(self.signature(view), action)])[-6:]

    def describe(self, view):
        sig = self.signature(view)
        repeated = [a for s,a in self.trace if s == sig]
        text = "Recent actions oldest first: " + (", ".join(a for _,a in self.trace) or "none") + "."
        if repeated:
            text += " Same view, facing, resources and pickaxe previously: " + ", ".join(repeated) + ". Try another route if stuck."
        return text


def user_message(obs, goal, memory=None):
    text = teacher_observation_message(obs)
    view = decode_observation(obs)
    extra = "Current subgoal: " + subgoal(view, goal)
    if memory is not None:
        extra += "\n" + memory.describe(view)
    return text.removesuffix(RESPONSE_FORMAT) + extra + "\n\n" + RESPONSE_FORMAT
