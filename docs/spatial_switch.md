# Switching from search to mining on Craftax

This exploratory development experiment reuses the 60 iron maps from the spatial comparison.
The intervention occurs when an iron-capable agent sees a lit iron cell for the first time.
It is permanent for the rest of the episode, including when the ore leaves the view.

| Arm | Before the trigger | After the trigger |
|---|---|---|
| weighted | Stone-weighted frontier search after crafting | Continue the same rule, including frontier exploration when no known path reaches ore |
| handoff | Identical logged prefix | Frozen GPT-2 selects every action |
| remember | Identical logged prefix | Only follow known routes to ore, otherwise GPT-2 acts |
| memory | Follow known routes after crafting, no frontier search | Same |
| subgoal | Ask for the stone pickaxe until equipped, then ask for iron | GPT-2 acts |

All arms use the same subgoal. The last two arms are independently recorded reference runs.
The map uses simulator coordinates for alignment and lit blocks from observations. A known
route requires a connected path on observed open ground to a cell beside ore. A blocked
deposit may require mining, which the navigation rule itself does not do.

## Reproduction

Run from the project root with the pinned Craftax source and the project environment on
the Python path. The inputs are the spatial archive and frozen student checkpoint identified
in `scripts/spatial_switch.py`. Use a fresh output directory for changed inputs. Individual
completed maps are reused on restart.

```powershell
$env:PYTHONPATH="$PWD\src;$PWD\third_party\craftax;$PWD\scripts"
.venv\Scripts\python.exe scripts/spatial_switch.py
.venv\Scripts\python.exe scripts/spatial_switch_report.py
```

The archive is the source of the three reference arms. The 28 episodes without the
pickaxe are retained unchanged in both interventions. The other 32 weighted episodes
are replayed in the simulator, checking the recorded milestones and controller actions.
The two policies start from the same pre-action state at first sight. Each uses the
same checkpoint, generation seed by absolute step, temperature and 43-action scoring.
The new continuations run on CPU with cached attention. Their first two model responses
are compared byte-for-byte to the uncached implementation. Small floating-point changes
across devices remain possible.

The primary comparisons are paired changes in success on all 60 maps relative to
weighted search. Gains and losses count maps, and step deltas use only shared successes.
The archive informed the hypothesis. These maps are exploratory, with no independent
confirmation or correction for multiple comparisons. Results cannot establish a training
effect. No new training, external teacher, or held-out test maps are used.

## Early switches on the same 60 maps

The iron-only reference is the remember arm above. Add the same search-to-route
handoff for trees, stone, or both before the stone pickaxe. Reset the sighting flag
when the required resource changes. The model still handles harvesting and crafting.
Each arm inherits the reference actions until it actually diverges. After divergence,
the same frozen GPT-2 generates continuations locally. Reuse these trajectories only
with this checkpoint. R1 and R3 must each generate their own reference.

From the project root on Windows with the archived spatial data, checkpoint and
per-map spatial_switch results present, run in PowerShell

```powershell
$env:PYTHONPATH="$PWD\src;$PWD\third_party\craftax;$PWD\scripts"
.venv\Scripts\python.exe scripts/early_switch.py
.venv\Scripts\python.exe scripts/early_switch_report.py
```

The first command resumes by skipping completed maps. Use separate output folders
for any changed protocol. The second verifies seeds and reference actions, then
writes maps.csv and summary.json under runs/early_switch only after all 60 maps.
Ore sightings count from the stone pickaxe onward. The paired tests are exploratory.
