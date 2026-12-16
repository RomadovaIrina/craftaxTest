# GRPO navigation on 60 additional Craftax maps

The question is whether the 40-map change in iron collection recurs on a
different set of maps. Use the 60 map, environment and generation seeds from
`runs/strict_iron/plan.json`. These maps were used for a prior navigation
experiment. They are disjoint from the recent 40, but have been seen during
the project. This is a follow-up analysis.

## What stays fixed

Use the two frozen GPT-2 GRPO last checkpoints from the goal-only runs with
learning rate 1e-6. Preserve the recent 40-map protocol. Each episode has one
goal, collect iron. Use student-v3, temperature 1, unrestricted text generation
and a per-episode random stream. End on success, environment termination or
500 steps. The earlier strict_iron experiment used a pickaxe subgoal, a
43-action sampling rule and a different baseline. Its 31/60 is not the control
for this comparison.

All three conditions consume the same observations and actions until an
intervention changes a sampled move. On divergence, copy the RNG, simulator
state, achievements and controller independently. Continue sampling a response
on every turn, even when a navigation rule takes over. The random streams
can diverge as soon as response lengths differ.

- Control executes the parsed response.
- Memory routes to reachable iron on the observed map, after the stone pickaxe.
- Memory plus search also explores the frontier before the first post-pickaxe
  sighting. The existing rule gives extra weight to terrain near stone.

The controller receives the decoded local observation and the last action.
It aligns overlapping views, drops ambiguous history and hands control to the
model when adjacent to ore. It cannot query simulator coordinates.

## Reproduce locally

From the project root, with the archived local weights and Python environment
present, run the following. Multiple workers can run the second command.
An interrupted run resumes at the first missing map and checkpoint.

```powershell
.venv\Scripts\python.exe scripts/grpo_spatial60.py --prepare
.venv\Scripts\python.exe scripts/grpo_spatial60.py --run
.venv\Scripts\python.exe scripts/check_grpo_spatial60.py
.venv\Scripts\python.exe scripts/grpo_spatial60_report.py
.venv\Scripts\python.exe scripts/build_review_report.py
```

The frozen plan and atomic per-map records live in `runs/grpo_spatial60/`.
Use `scripts/grpo_spatial60_report.py --progress` to see the subset completed
by both checkpoints. Short episodes may finish sooner. Only interpret the
full panel. The audit independently resets the game for each recorded arm
and verifies the actions against the navigation rule, event times and endings.
It does not rerun model inference.

## Analysis

The primary comparison is iron mined with memory plus search versus control,
paired on the same 60 maps for each seed separately. Count gains and losses,
report a two-sided exact McNemar test and a 95% paired bootstrap interval
with 10,000 resamples. Report the other two contrasts descriptively. For
steps to goal compare only joint successes. First ore visibility and first
adjacency are measured before an action, starting with the observation after
the pickaxe is crafted. All step numbers in `maps.csv` are one-based.
