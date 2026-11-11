# Pre-registration, round 9: exploration on top of DAPS (proxy disagreement, multi-round selection)

Written 2026-11-11, before any phase-2 run of these methods. Only one offline smoke test was inspected (window-open,
b250, seed 1, selection only, oracle diagnostics; no success rates).

## Motivation
DAPS (= proxy_top) is exploitation-only: it asks about pairs whose better segment has a high predicted return.
OPRIDE (Yang et al., ICLR 2026) asks about the pairs on which ensemble members disagree most about which trajectory is
better, after a filter to near-optimal behavior (their Algorithm 2), and asks sequentially. This round tests whether
that kind of exploration adds anything to DAPS, and whether one-shot selection is held back by never updating the proxy
(open question (d) of the proposal: does return-based selection close in on the region the proxy already likes?).

## Setup
Tasks window-open, door-open, lever-pull; budgets 250 and 1000; seeds 1–6; variant (ii) (`--replay-pool`); two-phase
protocol unchanged (warm-start 20 %, phase 2 E = 2 / 200k steps). Warm-start sets and phase-1 models are reused from
rounds 6 and 8, so every new run pairs with the existing uniform and proxy_top runs of the same (task, budget, seed).
New methods (research/algs/batch_selection.py, scripts/run_two_phase.py), proxy = 5 bootstrap MLPs as before:
  proxy_delta          top-k by Δ_R = std over members of (R(σ²) − R(σ¹)), each member's difference scaled by its std
                       over the candidates (pure disagreement, whole pool)
  proxy_top_delta      keep the 3k pairs with the highest predicted best return (proxy_top score), take the k with the
                       largest Δ_R (filter then disagreement; m = 3 fixed in advance)
  proxy_top_r4         proxy_top in 4 equal chunks; before each chunk the proxy is retrained on all labels revealed so far
  proxy_top_delta_r4   proxy_top_delta in 4 chunks, same retraining
IPL is trained once on the final labeled set in all arms, so the incremental-schedule confound of round 1 does not
apply. 4 methods × 3 tasks × 2 budgets × 6 seeds = 144 phase-2 runs.

## Analysis (exploratory, two-sided)
Primary contrasts: each new method − proxy_top on last-10 success, paired by (task, budget, seed), pooled over
36 pairs; two-sided Wilcoxon signed-rank with Holm correction over the 4 methods; report mean Δ with t-interval, wins,
and the same per budget. Secondary: each method − uniform, the same tests on AUC, per-task Δ, BC floor (iql_zero).

Decision rule. A method replaces proxy_top as the DAPS default only if (1) its Holm-adjusted p vs proxy_top < 0.05
with a positive mean, and (2) its mean Δ vs proxy_top is ≥ 0 at both budgets. Otherwise DAPS stays proxy_top and the
method is reported as an extension. For question (d): proxy_top_r4 − proxy_top significantly negative would be evidence
that the proxy closes in on its own region as it updates; otherwise there is no such evidence at these budgets.

Expectations written in advance: proxy_delta ≈ uniform or worse (disagreement alone, as with BALD); proxy_top_delta ≈
proxy_top; the multi-round arms are the ones that could help, mostly at b1000.

## Diagnostics (offline, per selected set)
Oracle return percentile of the better segment (max_pct), near-tie fraction (oracle |ΔR| below the pool median), batch
coverage (mean distance from each pool pair to its nearest selected pair in the raw pair embedding), label balance,
and, for the multi-round arms, max_pct per chunk.

## Known limitation
The proxy ensemble is not bit-reproducible: a fresh proxy_top selection overlapped the saved one by 56 % in the smoke
cell (75 % on average in the α-signal check). New arms are compared with the saved proxy_top runs, which are a valid
draw of that method; the extra variance only widens intervals.
