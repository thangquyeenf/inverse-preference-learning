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

## Addendum, 2026-11-12 ~17:00 (exploratory arm, written before any proxy_top_delta_r4 run on Robomimic)
Interim result (dense seeds 1–4, human seeds 1–3): proxy_top − uniform −0.09 on dense (0/4 wins), ≈0 on human. The dense
selection has the MetaWorld signature (max_pct 0.95 vs 0.66, near-tie 0.24 vs 0.50) but its segments sit late in the
demos (45 % in the last quarter vs 26 %). Hypothesis: on the staged shaped reward, filtering by return concentrates the
labels on the final stages and loses contrast on grasping. Added arm: proxy_top_delta_r4 on the dense pool (B = 500,
seeds 1–6, same phase 1), 6 runs after round 10. Reported against proxy_top and uniform (paired by seed, two-sided
Wilcoxon, last-10 and AUC) together with the same position diagnostic; exploratory only, it does not change the round-10
decision on DAPS.
