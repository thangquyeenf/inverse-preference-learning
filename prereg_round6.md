# Pre-registration, round 6: new MetaWorld v3 tasks

Written 2026-11-08 ~22:50 +07, before any screening result was inspected and before any proxy-based run on these tasks.

## Task selection (screening, already running)
Candidates: door-open, hammer, window-open, lever-pull, sweep, coffee-push (pools from scripts/create_metaworld_v3_pool.py).
Screening runs (output/metaworld_screen, seeds 1–2, 200k steps): `iql_zero` (BC floor) and `ipl_uniform`
(IPL + replay pool, 1000 uniform pairs with true labels). Metric: mean success of the last 10 evals, averaged over seeds.
A task is kept if
  1. ipl_uniform − iql_zero ≥ 0.15, and
  2. 0.30 ≤ ipl_uniform ≤ 0.85.
If more than 3 tasks pass, keep the 3 with the largest ipl_uniform − iql_zero. If fewer than 2 pass, stop and ask.
Proxy-based methods are not run during screening.

## Primary hypothesis
On the kept tasks, variant (ii) (`--replay-pool`), budgets 500 and 1000, seeds 1–6, two-phase protocol unchanged
(warm-start 20 %, phase 1 E = 5 / 30k steps, phase 2 E = 2 / 200k steps):
  proxy_top − uniform > 0 on last-10 success, paired by (task, budget, seed), pooled over tasks and budgets.
Test: one-sided Wilcoxon signed-rank, α = 0.05. Report mean Δ with t-interval, wins, IQM with stratified bootstrap.

## Secondary (reported, not confirmatory)
- Per-task and per-budget Δ; the same test on AUC.
- proxy_top − BC floor and uniform − BC floor (iql_zero, seeds 1–6, run alongside).
- Oracle selection diagnostics (max_pct, small_gap_frac).

## Notes
Screening uses only uniform labels and BC; any selection effect from it favors uniform (tasks where uniform happened
to do well), so it biases the primary test against proxy_top, not toward it.

## Addendum (2026-11-09, before running): rejected tasks, exploratory
After the primary test (confirmed, p = 1.7e-5), the same protocol is run on the three tasks rejected by screening
(hammer, coffee-push, sweep; B 500/1000, seeds 1–6, uniform + proxy_top, plus iql_zero seeds 1–6).
This is exploratory and not part of the primary hypothesis. Question: on tasks where uniform labels barely beat the
BC floor (as with lever-pull), does proxy_top still help? Report pooled and per-task Δ (proxy_top − uniform) and both
methods minus BC, two-sided Wilcoxon, no claim of confirmation.
