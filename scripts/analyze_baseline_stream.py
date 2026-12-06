"""
Confirmatory analysis of prereg_baseline_stream.md (BC, IPL, MR-IQL on the uniform pairs, variant (ii)).

For each budget and each comparison a - b: the mean over tasks of the per-task mean paired difference, a 95 %
hierarchical bootstrap interval (tasks, then seeds within a task; 10 000 draws), the number of tasks with a positive
mean and a two-sided Wilcoxon signed-rank test on the task means. Primary metric last10, secondary auc.
A (task, budget, seed) cell missing for BC, IPL or MR-IQL is dropped for every condition. IPL + proxy_top is
descriptive only and uses the cells where it exists.

Example:
    python scripts/analyze_baseline_stream.py
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

from clustered_stats import hierarchical_bootstrap, load

TASKS = ["window-open", "door-open", "lever-pull", "door-close", "plate-slide", "sweep-into", "drawer-open",
         "button-press", "coffee-push", "hammer", "sweep"]
BUDGETS = [50, 100, 250, 500, 1000]
COMPARISONS = [("mr_iql_uniform", "uniform", "1 primary"), ("uniform", "bc", "2"), ("mr_iql_uniform", "bc", "2"),
               ("mr_iql_uniform", "proxy_top", "3 descriptive")]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sweep", type=str, default="output/metaworld_two_phase")
    parser.add_argument("--bc", type=str, default="output/metaworld_trivial")
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()

    runs = load(args.sweep, "phase2_replay", 200000)
    runs = runs[runs["task"].isin(TASKS) & runs["budget"].isin(BUDGETS) & runs["seed"].isin(range(1, 6))]
    bc = []
    for task in TASKS:
        for seed in range(1, 6):
            f = os.path.join(args.bc, task, f"seed{seed}", "iql_zero", "log.csv")
            if not os.path.exists(f):
                continue
            e = pd.read_csv(f)[["step", "eval/success"]].dropna()
            if len(e) == 0 or e["step"].iloc[-1] < 0.975 * 200000:
                continue
            for budget in BUDGETS:  # BC does not depend on the budget.
                bc.append(dict(task=task, budget=budget, seed=seed, method="bc",
                               last10=e["eval/success"].iloc[-10:].mean(), auc=e["eval/success"].mean()))
    runs = pd.concat([runs, pd.DataFrame(bc)], ignore_index=True)

    rows, means_rows = [], []
    for metric in ("last10", "auc"):
        wide = runs.pivot_table(index=["task", "budget", "seed"], columns="method", values=metric)
        core = wide.dropna(subset=["bc", "uniform", "mr_iql_uniform"])
        print(f"{metric}: {len(core)} complete cells of {len(TASKS) * len(BUDGETS) * 5}, "
              f"{core['proxy_top'].notna().sum()} with proxy_top")
        for budget in BUDGETS:
            sub = core.xs(budget, level="budget")
            task_means = sub.groupby("task")[["bc", "mr_iql_uniform", "uniform", "proxy_top"]].mean()
            means_rows.append(dict(metric=metric, budget=budget, **task_means.mean().to_dict()))
            for a, b, question in COMPARISONS:
                diff = (sub[a] - sub[b]).dropna().rename("d").reset_index()
                per_task = diff.groupby("task")["d"].mean()
                boot = hierarchical_bootstrap(diff, args.draws, np.random.default_rng(0))
                nonzero = per_task[per_task != 0]
                rows.append(dict(
                    metric=metric, question=question, a=a, b=b, budget=budget, cells=len(diff), tasks=len(per_task),
                    delta=per_task.mean(), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5),
                    tasks_positive=int((per_task > 0).sum()), tasks_negative=int((per_task < 0).sum()),
                    wilcoxon_p=stats.wilcoxon(nonzero).pvalue if len(nonzero) else np.nan,
                ))
    out = pd.DataFrame(rows)
    means = pd.DataFrame(means_rows)
    pd.set_option("display.width", 220)
    print("\nMean over tasks of the task means")
    print(means.round(3).to_string(index=False))
    print("\nPaired differences a - b")
    print(out.round(4).to_string(index=False))
    os.makedirs(os.path.join(args.sweep, "plots"), exist_ok=True)
    out.to_csv(os.path.join(args.sweep, "plots", "baseline_stream_tests.csv"), index=False)
    means.to_csv(os.path.join(args.sweep, "plots", "baseline_stream_means.csv"), index=False)
