# PPO revision after the first GPU run (2026-12-08)

First run (lr 1e-5, 2 epochs, minibatch 16, no KL limit, shared critic gradient): the GPT-2 run finished with a
mean log-ratio statistic of 0.4-4.4 and 62-70% clipped samples; the hybrid run reached max |log ratio| 26 and
stopped in iteration 5 on the rollout/update likelihood check (one sample at 0.078, mean 0.0002, n = 4,045).

Changes, identical in R1, R2 and R3 (`configs/ppo_*.json`):

| Setting | Before | Now | Why |
|---|---|---|---|
| `lr` | 1e-5 | 3e-6 | updates were far outside the clipping range |
| `epochs` | 2 | 1 | same |
| `accum` | 1 | 4 (effective batch 64) | less noisy gradient and KL estimate |
| `target_kl` | none | 0.05, on a running mean of E[log old - log new] | stop an update that moves the policy too far |
| `detach_value`, `value_lr` | shared trunk, same lr | critic reads detached features, 3e-4 | the fresh critic no longer pushes gradients into the language model |
| `value_pre_epochs` | 0 | 1 | advantages come from a critic fitted on the rollout, not a random one |
| `recompute_logp_old` | false | true | the ratio baseline is the old policy scored by the update's own computation |
| likelihood check | abort if any sample differs by > 0.01 | abort if the mean differs by > 0.002 or more than 0.5% of samples differ by > 0.01 | isolated samples are counted and reported, a systematic difference still stops the run |
| development episodes | first 10 or 25 of the manifest (all "place table") | 25, five per goal | checkpoint selection on every goal |

The settings are a first correction, not tuned values: check `approx_kl`, `clip_frac`, `kl_stop` and
`identity_outliers` in the short runs (`run_next.sh`) before a long run. Tune on R1's development curve only.

# Second PPO revision (2026-12-09)

## What the first revision produced (final run, 60,000 steps per run)

| | R2 GPT-2 | R1 hybrid |
|---|---|---|
| Policy updates | 29, 20 episodes each | 29, 20 episodes each |
| KL per update (limit 0.05) | 0.001 mean, 0.0025 max | 0.0024 mean, 0.005 max |
| Samples outside the clip range | 0.5% | 1.8% |
| Updates cut short by the KL limit | 0 | 10, all on a 64-sample estimate of 0.05-0.08 |
| First response unchanged after PPO, same map and sampling seed | 72 of 100 | 84 of 100 |
| Critic: variance of return explained on the final-map episodes | 0.18 | 0.36 |
| Goal success in training rollouts, first 5 vs last 5 iterations | 0.71 -> 0.72 | 0.66 -> 0.71 (standard error 0.07) |

The first revision over-corrected: the policies barely moved. Three more faults were found afterwards:

- `run_final.sh` evaluated only `best.pt` (iteration 15 / 32,865 steps for R2, iteration 5 / 11,560 steps for R1),
  the best of six 25-episode development scores, and the starting policy was not a candidate. `last.pt`, the policy
  after the whole budget, was not evaluated. Fixed: both checkpoints are evaluated and labelled; iteration 0 is a candidate.
- The KL limit was judged on the last 4 minibatches (64 samples). For the hybrid a few responses whose chunk
  boundaries flip move that estimate above the limit while the update's mean KL is 0.002.
- The critic was one linear layer starting at zero, fitted for one pass per iteration; its quality was not logged.

## Changes, identical in R1 and R2 (`configs/ppo_v2_*.json`)

| Setting | First revision | Second revision | Why |
|---|---|---|---|
| `critic_warmup` | none | actor frozen for 2 to 4 iterations; released when the critic explains >= 0.5 of the return variance on a rollout it has not been fitted on; after 4 it is released anyway and the failed gate is recorded | advantages from an untrained critic are noise |
| `value_hidden` | 0 (one linear layer) | 128 (linear, tanh, linear) | a linear read-out explained 18-36% |
| critic passes per iteration | 1, each a pass through the language model | 3, on cached features (`value_minibatch` 64) | same computation (the critic input is detached), no extra cost |
| `advantages` | `after_fit` (critic fitted on the same rollout first) | `before_fit` (critic as it was when the rollout was collected) | a critic fitted on the rollout it scores shrinks the advantages; needed only while the critic started untrained |
| `detach_value` | true | true | the critic's gradient never reaches the language model, before or after the actor is released |
| `episodes_per_iter` | 20 | 100 | less noisy gradient, advantages normalised over ~10,000 steps |
| `epochs` | 1 | up to 3 | use each rollout more than once; rollouts are 97% of the hybrid's cost |
| `target_kl` | 0.05 on 64 samples | 0.02 on 1,024 samples (`kl_window` 64), never before a full window | a limit that binds on the policy's movement, not on estimator noise |
| `lr` | 3e-6 fixed | starts at 1e-5, then follows the measured KL (`lr_adapt`: divided by 1.5 after an update that hit or exceeded the limit, multiplied by 1.5 after one that ended below half of it; bounds 1e-6 to 1e-4; critic rate fixed at 3e-4) | the first run stepped far too far, the second far too little; the step now calibrates itself, separately for each model, by the same rule |
| `budget_env_steps` | 60,000 | 200,000, frozen iterations included | 580 episodes were too few to measure anything |
| `batch_envs` | 20 | 50 | rollout throughput only |
| development evaluation | 25 episodes every 5 iterations | all 50 every 5 iterations, iteration 0 included | checkpoint selection; `last.pt` is the reported result, `best.pt` is shown next to it |

Unchanged: reward (native Craftax reward + 1.0 on reaching the goal), episode limit 500, end on goal, sampling at
temperature 1, clip 0.2, gamma 0.99, GAE lambda 0.95, minibatch 16 x accumulation 4, seeds, training-map schedule.

## How the settings may be chosen, and what must be disclosed

- The first revision's policies were evaluated on the final maps before the second revision was designed. Both
  attempts are reported. The second revision was designed from training logs and the diagnostics above, not from
  per-map final results.
- `run_ppo_v2.sh dev` trains GPT-2 only and summarises its training log (`scripts/ppo_diagnose.py`): held-out critic
  quality, KL per update, share of updates cut short, learning-rate path, and goal success in training rollouts at
  the start (the frozen iterations are rollouts of the starting policy) against the end, with its standard error.
  It never runs the final manifest. Any change to the settings is decided from that summary and the development maps.
- `run_ppo_v2.sh final` then runs the hybrid with the same file-for-file settings and evaluates `last.pt` and
  `best.pt` of both runs on the final maps, once. If the GPT-2 settings were not changed after `dev`, its run is
  reused, not repeated.
- The two models may be released from the critic warm-up at different iterations and end with different learning
  rates. The rule and the total interaction budget are the same; the log records both.
