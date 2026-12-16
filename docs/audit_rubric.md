# Explanation audit rubric

The audit asks whether the teacher's `<reasoning>` text is usable as a training target. It is done on a
random sample drawn once (`scripts/audit.py sample`, fixed seed, stratified by goal and by whether the
episode reached its goal) and then frozen. Only well-formed responses are sampled; format validity is
reported separately by `scripts/dataset_stats.py`.

For each row of `labels.csv`, open the same `audit_id` in `sample.jsonl`, read `slm_input` (what the
agent saw) and `response`, and fill three columns with `1` (yes), `0` (no) or leave blank (cannot decide).
Put your name or initials in `labeller` and a short reason in `note` for every `0`.

| Column | Question | Mark 0 when |
|---|---|---|
| `obs_agreement` | Does every factual claim about the map, inventory or status match the input? | The text mentions an object, direction, distance or item count that the input does not show or contradicts. Claims about things outside the visible view count as wrong unless stated as a guess. |
| `action_consistency` | Is the chosen action the one the reasoning argues for, and does it do what the reasoning says? | The text says "move left" and the action is `RIGHT`; the text says "collect the tree" but the agent does not face a tree; the action needs something the inventory lacks. |
| `goal_relevance` | Does the reasoning explain how this move helps reach the assigned goal? | The text ignores the goal, pursues a different goal, or gives no reason at all. A sensible intermediate step (get wood before a table) counts as relevant. Survival actions count when the status makes them necessary. |

Rules:

- Judge only from `slm_input` and `response`. Do not use knowledge of what happened later in the episode.
- `state_changed` and `reward_env` in `sample.jsonl` are context for `action_consistency` (an action that
  did nothing is a hint, not proof, of an inconsistent explanation).
- Short reasoning is fine if it is correct. Length is not a criterion.
- Label in the order of `audit_id`; the rows are already shuffled.

Reporting: `scripts/audit.py summary` gives the rate and 95% Wilson interval per criterion, the share of
rows passing all three, and examples of failures. Hand labels and LLM-judge labels are reported separately.
What the audit cannot show: that an explanation describes the model's actual decision process.
