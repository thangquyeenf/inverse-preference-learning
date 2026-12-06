# Pre-registration: independent baseline stream (BC, IPL, MR-IQL)

Written 2026-11-16, before any MR-IQL run of this grid. Only a 3 000-step smoke test (drawer-open, B=250, seed 1,
success 0 at every eval) was run, to check the script and measure speed.

## What has already been seen
- BC (`iql_zero` in output/metaworld_trivial) and IPL uniform (`phase2_replay/uniform`) at every cell of the grid.
- A different reward-model pipeline (IQL on the reward of the query-scoring proxy, scripts/run_proxy_reward.py) at
  B=50/100 (11 tasks), 250 (8 tasks) and 500 (seeds 1–3). It tied IPL + proxy_top at 50/100 and was ahead at 250.
  This is the reason for the stream; its results are not part of the confirmatory comparison below.
- MR-IQL as defined here: nothing.

## Setup
- Conditions: BC = IQL with reward 0; IPL = IPL_IQL with uniform labels; MR-IQL = `PreferenceIQL` with
  configs/metaworld/mr_iql.yaml unchanged (scripts/run_mr_iql.py, condition `mr_iql_uniform`).
- No hyperparameter is tuned for any condition; IPL and MR-IQL both use the configs published with the IPL repo.
- Grid: 11 tasks x budgets 50, 100, 250, 500, 1000 x seeds 1–5 = 275 MR-IQL runs. BC does not depend on the
  budget (55 runs, existing). Variant (ii): policy and value train on the unlabeled pool transitions.
- Pairing: MR-IQL trains its reward on selection/uniform.npz, the pairs of the IPL uniform run of the same
  (task, budget, seed). 200 000 steps, eval every 2 500 steps, 20 episodes.

## Questions and analysis (two-sided, fixed before the runs)
Primary metric last-10 success, secondary AUC. Unit of inference: the task. For each budget, the mean over tasks
of the per-task mean paired difference, 95 % hierarchical bootstrap interval (tasks, then seeds; 10 000 draws),
number of tasks with a positive difference, and a two-sided Wilcoxon signed-rank test on the 11 task means.
1. MR-IQL − IPL (uniform labels) at each budget. Primary.
2. IPL − BC and MR-IQL − BC at each budget.
3. Descriptive only, not confirmatory (IPL + proxy_top was seen before): MR-IQL − IPL + proxy_top.
No pooling across budgets for the decision; no correction for the five budgets, which is stated with the result.

## How the result is reported
- Interval of (1) entirely above 0 at a budget: MR-IQL is the stronger baseline there and the thesis says DAPS
  improves IPL but IPL is not the method of choice at that budget.
- Entirely below 0: IPL is the stronger baseline there.
- Otherwise: reported as no measurable difference.
The main table has the columns BC, MR-IQL, IPL, IPL + DAPS whatever the outcome. The proxy-reward and OPRL-style
runs move to an ablation table.

## Known limits
- No tuning; reward network of MR-IQL is a single MLP trained for 20 000 steps whatever the budget (in the smoke
  test its training loss reached 0.0007 after 3 000 steps on 250 labels, so it may overfit small budgets).
- A run that fails is rerun once with the same seed; a cell still missing is dropped for every condition.
- A small variant (i) slice to compare the IPL / MR-IQL ranking with Table 3 of the paper is separate and not
  covered here.
