"""Strict response parsing, invalid-output policy, and teacher/student information parity."""
import pytest

from clat.env import ACTION_IDS, NOOP_ID, CraftaxAdapter, decode_observation
from clat.prompts import (
    RESPONSE_FORMAT, describe_observation, executed_action, parse_response, student_prompt,
    teacher_messages, teacher_observation_message, teacher_system_prompt,
)

OK = "<reasoning>The tree is east of me.</reasoning>\n<action>DO</action>"


@pytest.mark.parametrize("text,status", [
    (OK, "ok"),
    ("  \n" + OK + "\n\n", "ok"),
    ("<reasoning>a</reasoning><action>MAKE_WOOD_PICKAXE</action>", "ok"),
    ("I think so. " + OK, "extra_text"),
    (OK + " Done.", "extra_text"),
    ("<action>DO</action><reasoning>why</reasoning>", "extra_text"),
    ("<reasoning>a</reasoning>", "missing_tags"),
    ("<action>DO</action>", "missing_tags"),
    ("<reasoning>a</reasoning><action>DO", "missing_tags"),
    (OK + OK, "duplicate_tags"),
    ("<reasoning>a <reasoning>b</reasoning><action>DO</action>", "duplicate_tags"),
    ("<reasoning>   </reasoning><action>DO</action>", "empty_reasoning"),
    ("<reasoning>a</reasoning><action>do</action>", "invalid_action"),
    ("<reasoning>a</reasoning><action>Chop tree</action>", "invalid_action"),
    ("<reasoning>a</reasoning><action>MOVE_LEFT</action>", "invalid_action"),
    ("", "missing_tags"),
])
def test_parse_status(text, status):
    assert parse_response(text).status == status


def test_valid_action_mapping_and_no_silent_correction():
    p = parse_response("<reasoning>x</reasoning><action> PLACE_TABLE </action>")
    assert p.ok and p.action_id == ACTION_IDS["PLACE_TABLE"] and p.action_name == "PLACE_TABLE"
    bad = parse_response("<reasoning>x</reasoning><action>place_table</action>")
    assert not bad.ok and bad.action_name == "place_table" and bad.action_id is None
    assert executed_action(bad) == (NOOP_ID, True)
    assert executed_action(p) == (ACTION_IDS["PLACE_TABLE"], False)


def test_teacher_and_student_share_observation_text():
    a = CraftaxAdapter("collect_stone", 4, 5)
    body = describe_observation(decode_observation(a.obs))
    s = student_prompt(a.obs, "Collect stone.")
    t = teacher_observation_message(a.obs)
    assert body in s and body in t
    assert s.endswith(RESPONSE_FORMAT) and t.endswith(RESPONSE_FORMAT)
    sys = teacher_system_prompt("Collect stone.")
    assert "Collect stone." in sys and "MAKE_DIAMOND_ARMOUR" in sys and sys.rstrip().endswith("PLAY!")
    assert sys.count(": ") >= 43


def test_teacher_history_is_explicit():
    hist = [(f"obs{i}", f"resp{i}") for i in range(5)]
    m0 = teacher_messages("SYS", hist, "now", history_len=0)
    assert [m["content"] for m in m0] == ["SYS", "now"]
    m2 = teacher_messages("SYS", hist, "now", history_len=2)
    assert [m["content"] for m in m2] == ["SYS", "obs3", "resp3", "obs4", "resp4", "now"]
