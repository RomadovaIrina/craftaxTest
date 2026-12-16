"""Verify continuation RNG and archived policy identity at the first post-pick decision."""
import json

from grpo_spatial import MODELS, OUT, PLAN, ROOT, Sampler, save, sha


def main():
    import torch
    from clat.env import CraftaxAdapter
    torch.set_num_threads(1)
    plan = json.loads(PLAN.read_bytes())
    report = dict(plan=sha(PLAN), checks=[])
    with torch.inference_mode():
        for label in MODELS:
            path, digest = plan["checkpoints"][label]
            assert sha(ROOT / path) == digest
            sampler = Sampler(ROOT / path)
            for case in plan["cases"]:
                row = case["models"][label]
                k = row["pick"]
                if not k or k >= len(row["log"]):
                    continue
                goal, map_seed, env_seed, gen_seed = row["key"]
                env = CraftaxAdapter(goal, map_seed, env_seed, max_steps=500, end_on_goal=True)
                g = torch.Generator().manual_seed(gen_seed)
                for act, ntok, *_ in row["log"][:k]:
                    res = env.step(act)
                    torch.rand(ntok, generator=g, dtype=torch.float64)
                assert "MAKE_STONE_PICKAXE" in res.new_achievements
                expected, length = row["log"][k][:2]
                ref = torch.Generator().set_state(g.get_state())
                torch.rand(length, generator=ref, dtype=torch.float64)
                action = sampler(env.obs, g)
                report["checks"].append(dict(id=case["id"], model=label, tick=k+1,
                      action_ok=action == expected, length_ok=torch.equal(g.get_state(), ref.get_state())))
            print(label, len(report["checks"]), flush=True)
    save(OUT / "continuation.json", report)
    print("action and length matches", sum(r["action_ok"] and r["length_ok"] for r in report["checks"]))


if __name__ == "__main__":
    main()
