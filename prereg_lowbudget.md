# Pre-registration, round 8: low budgets

Written 2026-11-10, before any run at these budgets on these tasks.

## Setup
Tasks window-open, door-open, lever-pull (round-6 screening rule), clean labels, variant (ii) (`--replay-pool`),
budgets 50 and 100 (then 250 to complete the curve), seeds 1–6, two-phase protocol unchanged (warm-start 20 %,
so the proxy and the phase-1 model see only 10 / 20 / 50 labels), methods uniform and proxy_top.
Output output/metaworld_two_phase (same tree as round 6, so budgets 500/1000 come from round 6).

## Question (exploratory, two-sided)
Where does proxy_top stop helping? For each budget, report Δ = proxy_top − uniform on last-10 success with
t-interval, wins and two-sided Wilcoxon (18 pairs per budget), plus AUC.
Decision rule for the thesis: the smallest budget at which the pooled Δ has a 95 % interval entirely above 0 is
reported as the "safe" range; a budget with an interval entirely below 0 is reported as a breakdown, and then a
budget threshold rule (uniform below it) is adopted for DAPS. Otherwise DAPS stays proxy_top at every budget.
Secondary: oracle selection quality (max_pct, small_gap) and the proxy stability signals per budget.
