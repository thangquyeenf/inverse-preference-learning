# Pre-registration, round 10: confirmatory test of multi-round DAPS on held-out tasks

Written 2026-11-12 ~12:00, after round 9 (prereg_round9.md) and before any run of proxy_top_delta_r4 on these tasks.

## Why
In round 9 (window-open, door-open, lever-pull; exploratory), proxy_top_delta_r4 (keep the 3k pairs with the highest
predicted best return, take the k with the largest proxy disagreement on the return difference, in 4 chunks with the
proxy retrained on the revealed labels before each) beat proxy_top by +0.073 [+0.022, +0.125], 26/10, Holm p = 0.028,
and met the round-9 decision rule. The gain was concentrated on lever-pull (+0.15; the other two tasks +0.034, 15/24,
p = 0.21), so it needs confirmation on tasks that played no part in choosing it.

## Setup
Held-out tasks of round 5: door-close, plate-slide, sweep-into; budgets 250, 500 and 1000; seeds 1–6; variant (ii)
(`--replay-pool`); two-phase protocol unchanged. Warm-start sets, phase-1 models and the uniform and proxy_top phase-2
runs are reused from rounds 5 and 5b, so only proxy_top_delta_r4 is run: 3 × 3 × 6 = 54 phase-2 runs.

## Primary hypothesis
proxy_top_delta_r4 − proxy_top > 0 on last-10 success, paired by (task, budget, seed), pooled over 54 pairs.
One-sided Wilcoxon signed-rank, α = 0.05. Report mean Δ with t-interval, wins, IQM with stratified bootstrap.

## Secondary (reported, not confirmatory)
proxy_top_delta_r4 − uniform; per budget and per task; the same on AUC; the result without door-close (ceiling:
uniform 0.94–0.97 at B ≥ 500); oracle diagnostics (max_pct, near-tie fraction, max_pct per chunk).

## Consequence
If the primary test passes, the thesis method (DAPS) is the multi-round filter-then-disagree selection, with one-shot
proxy_top as its exploitation-only special case. If it fails, DAPS stays proxy_top and the multi-round result is
reported as task-dependent (exploratory).
