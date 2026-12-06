"""
MR-IQL baseline of the IPL paper on the saved uniform pairs of the two-phase sweep.

  mr_iql_uniform  PreferenceIQL with configs/metaworld/mr_iql.yaml as published (reward network, reward_steps, IQL
                  hyperparameters and actor schedule untouched). The reward network trains on the labels of
                  selection/uniform.npz, the pairs of phase2_replay/uniform, and IQL trains on the unlabeled pool
                  transitions (SegmentPoolReplay), the replay data of phase 2 with --replay-pool.
                  With --feedback-only the replay data stays EmptyDataset as published, so IQL trains on the labeled
                  segments only (variant (i), like phase 2 without --replay-pool) and runs go to phase2/.
With --no-schedule (exploratory, not pre-registered) the cosine schedule of the actor is dropped and runs go to
mr_iql_uniform_nosched/.
With --selection proxy_top (exploratory, not pre-registered) the reward network trains on the labels of
selection/proxy_top.npz, the pairs DAPS chose (warm-start + top-d(x) batch), and runs go to mr_iql_proxy_top/.
Unlike scripts/run_proxy_reward.py nothing here comes from the proxy that scores queries.
Runs go to <out>/<task>/b<budget>/seed<s>/phase2_replay/mr_iql_uniform/ (phase2/ with --feedback-only) so scripts/clustered_stats.py can pair them
with the phase 2 runs.

Example:
    python scripts/run_mr_iql.py --jobs 9
    python scripts/run_mr_iql.py --jobs 9 --feedback-only
    python scripts/run_mr_iql.py --out /tmp/smoke --tasks drawer-open --seeds 1 --steps 500
"""
import argparse
import copy
import itertools
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from run_two_phase import REPO, pool_path, train

CONDITION = "mr_iql_uniform"


def mr_iql_config(task, data_path, seed, total_steps, eval_freq, replay_pool=True, schedule=True):
    with open(REPO / "configs/metaworld/mr_iql.yaml") as f:
        config = copy.deepcopy(yaml.safe_load(f))
    config["seed"] = seed
    config["eval_env"] = f"mw_{task}-v2"
    config["dataset_kwargs"]["feedback_kwargs"]["path"] = str(data_path)
    if replay_pool:
        config["dataset_kwargs"]["replay_class"] = "SegmentPoolReplay"
        config["dataset_kwargs"]["replay_kwargs"]["path"] = str(pool_path(task))
    config["trainer_kwargs"]["total_steps"] = total_steps
    config["trainer_kwargs"]["eval_freq"] = eval_freq
    if schedule:
        config["schedule_kwargs"]["actor"]["T_max"] = total_steps
    else:  # Constant actor learning rate, like configs/metaworld/ipl_iql.yaml and the BC control.
        config["schedule"] = None
        del config["schedule_kwargs"]
    return config


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="output/metaworld_two_phase")
    parser.add_argument("--selections", type=str, default=None, help="Sweep to read selection/ from (default: --out)")
    parser.add_argument("--tasks", nargs="+", default=[
        "window-open", "door-open", "lever-pull", "door-close", "plate-slide", "sweep-into", "drawer-open",
        "button-press", "coffee-push", "hammer", "sweep"])
    parser.add_argument("--budgets", nargs="+", type=int, default=[50, 100, 250, 500, 1000])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--jobs", type=int, default=9)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--eval-freq", type=int, default=2500)
    parser.add_argument("--feedback-only", action="store_true", help="Keep the published EmptyDataset replay (variant (i))")
    parser.add_argument("--no-schedule", action="store_true",
                        help="Exploratory: drop the cosine actor schedule; runs go to mr_iql_uniform_nosched")
    parser.add_argument("--selection", type=str, default="uniform",
                        help="Saved selection whose labels train the reward network (uniform or proxy_top)")
    parser.add_argument("--reverse", action="store_true", help="Run the job list backwards (to share a sweep with another process)")
    parser.add_argument("--skip-started", action="store_true", help="Skip runs another process has already started")
    args = parser.parse_args()
    eval_freq = min(args.eval_freq, args.steps)
    condition = f"mr_iql_{args.selection}" + ("_nosched" if args.no_schedule else "")

    # Order by seed first so a partial sweep still covers every task and budget.
    jobs = []
    for seed, budget, task in itertools.product(args.seeds, args.budgets, args.tasks):
        cell = Path(task) / f"b{budget}" / f"seed{seed}"
        data = (Path(args.selections or args.out) / cell / "selection" / f"{args.selection}.npz").resolve()
        if not data.exists():
            print(f"no selection in {cell}", flush=True)
            continue
        jobs.append((Path(args.out) / cell / ("phase2" if args.feedback_only else "phase2_replay") / condition,
                     mr_iql_config(task, data, seed, args.steps, eval_freq, replay_pool=not args.feedback_only,
                                   schedule=not args.no_schedule)))
    if args.reverse:
        jobs = jobs[::-1]
    print(f"{len(jobs)} runs", flush=True)

    def run(job):
        if args.skip_started and (job[0] / "launch_config.yaml").exists():
            return f"skip (started) {job[0]}"
        return train(*job, args.device)

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for msg in pool.map(run, jobs):
            print(msg, flush=True)
