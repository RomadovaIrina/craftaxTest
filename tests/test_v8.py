from types import SimpleNamespace
import pytest
import clat.prompts as prompts
from clat.env import Entity,CENTER
from clat.v8 import Recent, subgoal


def scene():
    return SimpleNamespace(blocks=[["GRASS"]*11 for _ in range(9)], facing="east", pickaxe="none",
                           resources={"wood":3,"stone":0}, floor=0, items=[],creatures=[],projectiles=[])


def test_table_blocked_by_mob_only_for_new_version(monkeypatch):
    s=scene()
    s.creatures=[Entity('creature','cow',CENTER[0],CENTER[1]+1)]
    monkeypatch.setattr(prompts,"STUDENT_PROMPT_VERSION","student-v3")
    assert "PLACE_TABLE yes" in prompts.describe_surroundings(s)[-1]
    monkeypatch.setattr(prompts,"STUDENT_PROMPT_VERSION","student-v4")
    assert "PLACE_TABLE no" in prompts.describe_surroundings(s)[-1]
    s.creatures.clear()
    s.projectiles=[Entity('projectile','arrow',CENTER[0],CENTER[1]+1)]
    assert "PLACE_TABLE yes" in prompts.describe_surroundings(s)[-1]


def test_stage_after_spending_resources():
    s=scene()
    s.resources["wood"]=0
    s.pickaxe="stone"
    assert subgoal(s,"collect_iron").startswith("Find iron")
    s.pickaxe="wood"
    assert subgoal(s,"collect_iron").startswith("Find stone")
    s.resources["stone"]=1
    assert "3" in subgoal(s,"make_stone_pickaxe")
    s.blocks[3][4]="CRAFTING_TABLE"
    s.resources["wood"]=1
    assert "MAKE_STONE_PICKAXE" in subgoal(s,"collect_iron")
    s.pickaxe="none"
    assert "MAKE_WOOD_PICKAXE" in subgoal(s,"collect_iron")


def test_memory_is_local_bounded_and_includes_only_past_actions():
    s=scene()
    m=Recent()
    assert "none" in m.describe(s)
    m.remember(s,"RIGHT")
    assert "previously: RIGHT" in m.describe(s)
    s.resources["wood"]=2
    assert "previously" not in m.describe(s)
    for _ in range(6):
        m.remember(s,"DO")
    assert "RIGHT" not in m.describe(s)
    assert not Recent().trace


def test_resume_v8_rebuilds_memory(tmp_path,monkeypatch):
    import clat.data as data
    from clat.teacher import StubTeacher
    from clat.v8 import VERSION
    for mod in (data,prompts):
        monkeypatch.setattr(mod,"STUDENT_PROMPT_VERSION","student-v4")
    row=data.make_manifest("synthetic",1,goals=["collect_iron"])[0]
    proto=dict(max_steps=5,end_on_goal=True,history_len=0,prompt_version=VERSION,recent_memory=True)
    records=[]
    for retry in (True,False):
        store=data.EpisodeStore(tmp_path/str(retry))
        agent=StubTeacher()
        args=store,row,agent,proto,{"id":agent.teacher_id}
        if retry:
            with pytest.raises(RuntimeError,match="simulated crash"):
                data.run_episode(*args,crash_after_steps=3)
        data.run_episode(*args)
        records.append([s["teacher_messages_wo_system"] for s in store.load_episode(row["episode_id"])["steps"]])
    assert len(records[0])==5 and records[0]==records[1]
    assert "Recent actions oldest first: none." in records[0][0][0]["content"]
    assert "Recent actions oldest first: none." not in records[0][1][0]["content"]


def test_v7_plan_changes_only_user_message_on_dev(tmp_path, monkeypatch):
    import clat.data as data
    from clat.teacher import StubTeacher
    for mod in (data, prompts):
        monkeypatch.setattr(mod, "STUDENT_PROMPT_VERSION", "student-v4")
    row=data.make_manifest("dev",1,goals=["collect_iron"])[0]
    proto=dict(max_steps=1,end_on_goal=True,history_len=0,
               prompt_version="balrog-style-craftax-adaptation-v7")
    agent=StubTeacher()
    systems=[]
    for flag in (False,True):
        store=data.EpisodeStore(tmp_path/str(flag))
        data.run_episode(store,row,agent,dict(proto,inventory_plan=flag),{"id":agent.teacher_id})
        record=store.load_episode(row["episode_id"])
        systems.append(record["meta"]["teacher_system_prompt"])
        text=record["steps"][0]["teacher_messages_wo_system"][-1]["content"]
        assert ("Current subgoal:" in text) == flag
        assert "Recent actions" not in text
    assert systems[0]==systems[1]
    with pytest.raises(data.ReplayMismatch, match="dev-only"):
        data.run_episode(store,dict(row,split="dataset"),agent,dict(proto,inventory_plan=True),
                         {"id":agent.teacher_id})
