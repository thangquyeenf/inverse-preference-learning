# Pre-registration, round 7: noisy labels

Written 2026-11-10, before any run with noisy labels.

## Setup
Tasks: window-open, door-open, lever-pull (the tasks kept by the round-6 screening rule, prereg_round6.md).
Variant (ii) (`--replay-pool`), budget 1000, seeds 1–6, two-phase protocol unchanged (warm-start 20 %, phase 1
E = 5 / 30k steps, phase 2 E = 2 / 200k steps), methods uniform and proxy_top.
All labels the learner sees, including the warm-start labels used to train the proxy, come from a noisy teacher
(scripts/make_noisy_pool.py), both set to 20 % expected disagreement with the clean labels:
  flip20  each label flipped independently with probability 0.2
  bt20    Bradley–Terry teacher on the oracle return difference, beta set so that disagreement = 0.2
          (near-tied pairs are noisy, clear pairs are not)
Warm-start indices are the same as in round 6 (rng seeded by seed and budget), so cells pair with round-6 b1000.
Evaluation uses the true environment success, as before.

## Primary hypothesis
Pooled over both teachers, 3 tasks and 6 seeds (36 pairs): proxy_top − uniform > 0 on last-10 success,
paired by (teacher, task, seed). One-sided Wilcoxon signed-rank, α = 0.05. Report mean Δ with t-interval, wins.

## Secondary (reported, not confirmatory)
- Δ per teacher and per task; the same test on AUC.
- Robustness: change from clean labels, (Δ_noisy − Δ_clean) paired with round-6 b1000 cells, and the drop of each
  method (noisy − clean) per teacher.
- Realized label error rate in the selected sets (label vs label_clean), uniform vs proxy_top, per teacher.
  Expectation: under bt20, proxy_top's sets have fewer errors because it picks pairs with larger return gaps;
  under flip20 both are ≈ 0.2. If the gain holds under flip20, it does not come only from avoiding noisy pairs.
- BC floor (iql_zero, round 6) as reference.
