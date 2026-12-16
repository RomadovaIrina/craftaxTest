import copy
import os
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
with patch.dict(os.environ):
    import grpo_sft60_report as analysis


def test_comparison_rejects_seed_or_protocol_changes():
    plan = dict(rows=[dict(id="r", map_seed=1, env_seed=2, gen_seed=3)],arms=["control","memory","search"],
                goal="collect_iron",prompt="student-v3",max_steps=500,temperature=1,generation="free",
                initial_policy="x",grpo_init={m:dict(policy_hash="x") for m in analysis.job.MODELS})
    analysis.match_plan(plan,plan)
    for k in ("map_seed","env_seed","gen_seed"):
        changed = copy.deepcopy(plan)
        changed["rows"][0][k] += 5
        with pytest.raises(ValueError):
            analysis.match_plan(plan, changed)
    with pytest.raises(ValueError):
        analysis.match_plan(plan, dict(plan, generation="slot"))
    with pytest.raises(ValueError):
        analysis.match_plan(dict(plan,initial_policy="y"),plan)


def test_same_navigation_per_pair_and_shared_outcomes():
    def run(i,arm,m):
        n = {"sft":11, "slow_s0":13, "slow_s1":12}[m] if arm=="search" else 7
        return dict(iron=i<n, steps=20 if m=="sft" else 18, overrides=[],pick=4,
                    ore=9 if i<n else None,adjacent=12 if i<n else None)
    groups = {m:{i:{arm:run(i,arm,m) for arm in analysis.job.ARMS} for i in range(60)}
              for m in analysis.MODELS}
    out = analysis.summarize(groups)
    assert out["sft_navigation"]["search"]["b_only"] == 4
    assert out["arms"]["control"]["pairs"]["slow_s0"]["b_only"] == 0
    search = out["arms"]["search"]
    assert search["shared"] == {"gains":[11],"losses":[]}
    for m, n in zip(analysis.job.MODELS,(2,1)):
        d = search["pairs"][m]
        assert (d["n"],d["common"],d["b_only"],d["median_step_delta"]) == (60,11,n,-2)
        assert d["sft_stage_on_gain"] == {"pick":n}
    del groups["slow_s1"][59]
    with pytest.raises(ValueError):
        analysis.summarize(groups)
