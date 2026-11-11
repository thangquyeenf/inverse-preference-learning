# Pre-registration: second domain, Robomimic Can (mh)

Written 2026-11-11, after screening (output/robomimic_screen, rule in its README.txt, written before any result) and
before any proxy-based run on Robomimic.

## Screening outcome (last-10 eval success, seeds 1–2, 300k steps)
  can  human pool (B=250):  ipl_uniform 0.38, iql_zero 0.19, gap +0.18  -> kept
  can  dense pool (B=500):  ipl_uniform 0.35, iql_zero 0.19, gap +0.15  -> kept (at the threshold)
  lift human / dense:       ipl_uniform 0.64 / 0.67 < iql_zero 0.77     -> rejected (behavior cloning already solves it)

## Setup
Task can (mh, every demo in the replay data, as in the IPL paper), two pools:
  human  the ~500 human-labeled pairs of Preference Transformer (ties kept as 0.5), B = 250
  dense  5000 pairs labeled by the shaped-reward oracle, B = 500
Two-phase protocol as on MetaWorld (warm-start 20 %, phase 1 E = 5 / 30k steps, one-shot selection, phase 2 E = 2),
phase 2 300k steps with eval every 25k (25 episodes, horizon 400), seeds 1–6, methods uniform and proxy_top.
24 phase-2 runs. The human pool is small (≈450 candidates for 200 picks), so there is little room for selection;
the dense pool is the main test and the human pool is reported as a check with real labels.

## Analysis (exploratory, two-sided; Robomimic was not part of any confirmatory hypothesis)
proxy_top − uniform on last-10 success, paired by (pool, seed): mean Δ with t-interval, wins, two-sided Wilcoxon,
per pool and pooled (12 pairs); the same on AUC; both methods minus the BC floor (iql_zero seeds 1–2 from screening,
extended to seeds 1–6). Oracle diagnostics (max_pct and near-tie fraction under the dense reward) for each selected set.
A positive pooled Δ is reported as "the gain carries over to a second domain"; a null or negative one as a limitation.
