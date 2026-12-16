import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from clat.grpo import grouped_schedule, outcome_advantages, grpo_policy_loss
from clat.ppo import Rollout, ppo_update, sequence_logprobs
from clat.models import ActorCritic
from clat.models.gpt2 import GPT2, GPT2Config
from clat.tokenization import ByteTokenizer


def episodes(scores, lengths=None):
    rows = grouped_schedule(0, len(scores), 0, 4)
    return [dict(row, return_total=x, n_steps=n, goal_reached=x > 1)
            for row, x, n in zip(rows, scores, lengths or [1]*len(rows))]


def test_balanced_repeated_maps():
    rows = grouped_schedule(0, 20, 0, 4)
    assert len({r["goal"] for r in rows}) == 5
    assert len({r["episode_id"] for r in rows}) == len({r["gen_seed"] for r in rows}) == 20
    for i in range(0,20,4):
        assert len({(r["map_seed"],r["env_seed"],r["goal"]) for r in rows[i:i+4]}) == 1
    assert not {r["map_seed"] for r in rows} & {r["map_seed"] for r in grouped_schedule(1,20,0,4)}


def test_verl_outcome_groups_and_equal_episode_weight():
    eps = episodes([0,0,2,2,4,4,4,4], [1,2,3,4,1,1,1,1])
    adv, w, stats = outcome_advantages(eps,4)
    assert stats['tied_groups'] == stats['groups_with_mixed_success'] == 1
    assert adv[:3].tolist() == pytest.approx([-0.866025]*3,abs=2e-6)
    assert adv[3:10].min() > 0 and not adv[10:].any()
    assert (adv*w).mean().item() == pytest.approx(0,abs=1e-6)
    lp = torch.zeros_like(adv,requires_grad=True)
    grpo_policy_loss(lp,lp.detach(),adv,w,.2).backward()
    assert lp.grad[:3].min()>0 and lp.grad[3:10].max()<0
    assert lp.grad[0].item() == pytest.approx(-lp.grad[6:10].sum().item())


def test_goal_only_ignores_progress_in_homogeneous_groups():
    eps = episodes([4.1, 5.1, 4.1, 5.1, 5, 6, 7, 8])
    for e in eps[:4]:
        e["goal_reached"] = False
    adv, _, stats = outcome_advantages(eps, 4, score_mode="goal_only")
    assert not adv.any()
    assert stats["tied_groups"] == 2 and stats["groups_with_mixed_success"] == 0
    assert stats["groups"][0]["scores"] == [0] * 4
    assert stats["groups"][0]["returns"] == [4.1, 5.1, 4.1, 5.1]
    assert stats["groups"][1]["scores"] == [1] * 4
    assert outcome_advantages(eps, 4)[0][1] > 0


def test_goal_only_rewards_success_even_with_lower_return():
    eps = episodes([10, 9, 8, 1], [1, 2, 3, 5])
    for i, e in enumerate(eps):
        e["goal_reached"] = i == 3
    adv, w, stats = outcome_advantages(eps, 4, score_mode="goal_only")
    assert adv[:6].max() < 0 and adv[6:].min() > 0
    assert (adv*w).mean().item() == pytest.approx(0, abs=1e-6)
    assert stats["outcome_mean"] == 0.25
    assert stats["groups_with_mixed_success"] == 1
    with pytest.raises(ValueError, match="score"):
        outcome_advantages(eps, 4, score_mode="typo")


@pytest.mark.parametrize("key",["map_seed","env_seed","goal","gen_seed"])
def test_mixed_group_rejected(key):
    eps=episodes([0,1,2,3])
    eps[1][key]=eps[0][key] if key=="gen_seed" else -1
    with pytest.raises(ValueError):
        outcome_advantages(eps,4)


@pytest.mark.parametrize('ties',[True,False])
@pytest.mark.parametrize('mode', ['return_total', 'goal_only'])
def test_real_update_only_trains_actor(ties, mode):
    torch.manual_seed(7)
    tok=ByteTokenizer()
    model=GPT2(GPT2Config(vocab_size=tok.vocab_size,n_layer=1,d_model=32,n_head=4,d_ff=64,n_ctx=64))
    pol=ActorCritic(model,value_init_seed=0).eval()
    pol.value_head.requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    ro=Rollout(prompts=[[1,2]]*4,responses=[[3],[4],[5],[6]],rewards=[0]*4,
               episodes=episodes([1]*4 if ties else [0,0,2,2]))
    if mode == "goal_only":
        for i, e in enumerate(ro.episodes):
            e["return_total"] = i if ties else 0
    with torch.no_grad():
        old=sequence_logprobs(pol,tok.pad_id,ro.prompts,ro.responses)
    ro.values=old['values'].tolist()
    ro.logp_old=old['logp'].tolist()
    head=[p.clone() for p in pol.value_head.parameters()]
    actor=[p.detach().clone() for p in model.parameters()]
    cfg=dict(update_rule="verl_grpo",group_size=4,minibatch=4,identity_tol=.01,epochs=1,
             vf_coef=0.,clip=.2,grad_clip=1.,recompute_logp_old=True)
    result=ppo_update(pol,opt,tok,ro,dict(cfg,grpo_score=mode),0,log=lambda _:None)
    assert result["actor_updated"] is (not ties)
    assert all(torch.equal(p,q) for p,q in zip(head,pol.value_head.parameters()))
    assert any(not torch.equal(p,q) for p,q in zip(actor,model.parameters())) is (not ties)
