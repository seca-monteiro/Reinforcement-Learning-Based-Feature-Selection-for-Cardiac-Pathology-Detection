"""Run the experiments in parallel. Finished tasks are skipped, so runs can be resumed."""

import argparse
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# One thread per process; must be set before importing numpy.
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fselect.config import EXPERIMENTS, RESULTS, TRAINING_STEPS
from fselect.runner import run_agent, run_baselines


def list_tasks(names, results, steps):
    tasks = []
    for name in names:
        experiment = EXPERIMENTS[name]
        for p in experiment.partitions:
            path = results / name / f"baselines_p{p}.json"
            tasks.append((path, run_baselines, (name, p, path, steps)))
            for algorithm in experiment.algorithms:
                for seed in experiment.seeds:
                    path = results / name / f"{algorithm}_p{p}_s{seed}.json"
                    tasks.append((path, run_agent, (name, p, algorithm, seed, path, steps)))
    return tasks


def run_task(function, arguments):
    warnings.filterwarnings("ignore", category=UserWarning)
    function(*arguments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--steps", type=int, default=TRAINING_STEPS, help="RL training steps")
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()

    tasks = list_tasks(args.experiments, args.results, args.steps)
    pending = [task for task in tasks if not task[0].exists()]
    print(f"{len(tasks)} tasks, {len(pending)} pending", flush=True)

    start, failures = time.perf_counter(), 0
    with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as pool:
        futures = {pool.submit(run_task, function, arguments): path
                   for path, function, arguments in pending}
        for i, future in enumerate(as_completed(futures), 1):
            label = futures[future].relative_to(args.results).with_suffix("")
            hours = (time.perf_counter() - start) / 3600
            error = future.exception()
            failures += error is not None
            status = f"failed: {error!r}" if error else "done"
            print(f"[{i}/{len(pending)}, {hours:.2f} h] {label} {status}", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
