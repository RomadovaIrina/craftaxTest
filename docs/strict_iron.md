# Prospective iron replication on fresh maps

Fixed before collection. Use 60 independent new map seeds generated with Python
Random(1212202683), independent environment and sampling seeds per map, matched
across arms. Exclude project manifests. No optional stopping, substitutions, tuning
or merging with the earlier development maps. Use the same frozen GPT-2 and
student-v3 prompt, 43-action slot sampling, temperature 1, seed stride 2**32+1000003,
and a 500-step cap. Run each trajectory independently from reset on CPU.

All arms share the explicit stone-pickaxe subgoal, inventory rules, and iron search
followed by remembered routes. Iron uses GPT-2 alone before the stone pickaxe.
Known additionally routes to remembered trees and stone. Search additionally uses
the existing frontier rule before the first sighting for each such request, with
stone weighting for stone. Once adjacent, GPT-2 acts. The controller sees only
decoded observations and its last executed action. It aligns consecutive lit views
by counting matching blocks for stay vs commanded move. Ties discard the map.
No absolute position, simulator movement flag, achievement feedback or replay
enters decisions. The simulator scores outcomes and terminates episodes.

Primary contrast: search minus iron for iron mined within 500 steps, two-sided
exact McNemar at .05 with paired bootstrap 95% interval. Only if positive and
significant, test search minus known at .05 in fixed sequence. Report both
contrasts regardless. Secondary descriptive outcomes include pickaxe, ore seen
after pickaxe, navigation actions and map resets. No cross-device comparisons.
This tests a hand-engineered navigation system on one task and checkpoint.
It does not establish a training effect or generalization to other tasks.
