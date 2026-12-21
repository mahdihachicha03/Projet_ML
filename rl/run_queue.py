from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RUNS_DIR = Path("runs/rl")
HUMAN_BC = "runs/2020_human_bc_baseline/best_policy.pt"
HUMAN_BC_BALANCED = "runs/2020_human_bc_balanced/best_policy.pt"
LAYOUTS = ["cramped_corridor", "counter_circuit", "soup_coordination"]
# counter_circuit is left out by default: with the final reward shaping its
# agents did not learn at all (no change in the policy after 350k steps), and
# the CPU budget did not allow further tuning. Pass --layouts to include it.
DEFAULT_LAYOUTS = ["cramped_corridor", "soup_coordination"]

METHOD_ARGS = {
    "ppo": ["--critic", "local", "--arch", "cnn"],
    "mappo": ["--critic", "central", "--arch", "cnn"],
    "mappo_attn": ["--critic", "central", "--arch", "attention"],
}

# The experiment plan, in launch order. The first two runs check the final
# reward shaping on the hardest layout and on the layout used for attention;
# the long attention runs go next so they overlap with the short CNN runs.
# Attention is only run on cramped_corridor to fit a ~10 hour CPU budget.
JOBS = [
    ("counter_circuit", "mappo", 0),
    ("cramped_corridor", "ppo", 0),
    ("cramped_corridor", "mappo_attn", 0),
    ("cramped_corridor", "mappo_attn", 1),
    ("cramped_corridor", "ppo", 1),
    ("cramped_corridor", "mappo", 0),
    ("cramped_corridor", "mappo", 1),
    ("counter_circuit", "ppo", 0),
    ("counter_circuit", "ppo", 1),
    ("counter_circuit", "mappo", 1),
    ("soup_coordination", "ppo", 0),
    ("soup_coordination", "ppo", 1),
    ("soup_coordination", "mappo", 0),
    ("soup_coordination", "mappo", 1),
]

_log_lock = threading.Lock()


def log(message: str, log_path: Path):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}"
    with _log_lock:
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def keep_awake():
    """Ask Windows not to sleep while this process runs (reverts automatically on exit)."""
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def last_progress_line(path: Path) -> str:
    if not path.exists():
        return ""
    lines = [l for l in path.read_text(encoding="utf-8", errors="replace").splitlines() if l.startswith("update")]
    return lines[-1] if lines else ""


def run_dir(layout: str, method: str, seed: int) -> Path:
    return RUNS_DIR / layout / f"{method}_s{seed}"


def is_finished(layout: str, method: str, seed: int) -> bool:
    return (run_dir(layout, method, seed) / "final_actor.pt").exists()


def train(job, args, log_path: Path) -> bool:
    layout, method, seed = job
    out = run_dir(layout, method, seed)
    name = f"{layout}/{method}_s{seed}"
    if is_finished(*job):
        log(f"skip   {name} (already finished)", log_path)
        return True
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        args.python, "-m", "rl.ppo",
        "--layout", layout,
        "--output-dir", str(out),
        "--seed", str(seed),
        "--total-steps", str(args.steps),
        "--threads", str(args.threads),
        "--resume",
        *METHOD_ARGS[method],
    ]
    for attempt in range(1 + args.retries):
        resuming = (out / "checkpoint.pt").exists()
        log(f"{'resume' if resuming else 'start '} {name}", log_path)
        started = time.time()
        # Append so the log of an interrupted run is kept when it resumes.
        with open(out / "train.log", "a", encoding="utf-8") as f:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        minutes = (time.time() - started) / 60
        if code == 0 and is_finished(*job):
            log(f"done   {name} in {minutes:.0f} min", log_path)
            return True
        log(f"FAILED {name} (exit code {code}) after {minutes:.0f} min; see {out / 'train.log'}", log_path)
        if attempt < args.retries:
            time.sleep(30)  # e.g. let memory free up before resuming
    return False


def evaluate(layout: str, args, log_path: Path) -> bool:
    out = RUNS_DIR / layout / "eval"
    if (out / "summary.json").exists() and not args.force_eval:
        log(f"skip   eval {layout} (already done)", log_path)
        return True
    agents = [
        f"{method}/s{seed}=sample:{run_dir(layout, method, seed) / 'final_actor.pt'}"
        for (job_layout, method, seed) in JOBS
        if job_layout == layout
    ]
    agents += [f"human_bc=sample:{HUMAN_BC}", f"human_bc_balanced=sample:{HUMAN_BC_BALANCED}"]
    log(f"start  eval {layout}", log_path)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        args.python, "-m", "rl.evaluate",
        "--layout", layout,
        "--episodes", str(args.episodes),
        "--output-dir", str(out),
        "--agents", *agents,
    ]
    with open(out / "evaluate.log", "w", encoding="utf-8") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    log(f"{'done  ' if code == 0 else 'FAILED'} eval {layout}", log_path)
    return code == 0


def main():
    global RUNS_DIR
    parser = argparse.ArgumentParser(
        description="Run every planned training job, then cross-play evaluation. "
                    "Safe to stop and rerun: finished runs are skipped, interrupted runs resume."
    )
    parser.add_argument("--workers", type=int, default=2, help="Training runs at the same time")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads per run")
    parser.add_argument("--steps", type=int, default=2_000_000)
    parser.add_argument("--episodes", type=int, default=10, help="Evaluation games per agent pair")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--retries", type=int, default=2, help="Resume a crashed run up to N more times")
    parser.add_argument("--force-eval", action="store_true", help="Redo evaluations that already exist")
    parser.add_argument("--list", action="store_true", help="Only show the plan and what is finished")
    parser.add_argument("--runs-dir", default=str(RUNS_DIR), help="Where run folders are written")
    parser.add_argument("--layouts", nargs="+", choices=LAYOUTS, default=DEFAULT_LAYOUTS)
    args = parser.parse_args()
    RUNS_DIR = Path(args.runs_dir)
    jobs = [job for job in JOBS if job[0] in args.layouts]

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = RUNS_DIR / "queue.log"

    if args.list:
        for job in jobs:
            d = run_dir(*job)
            state = ("finished" if is_finished(*job)
                     else "partial (will resume)" if (d / "checkpoint.pt").exists()
                     else "not started")
            print(f"{d.as_posix():42} {state}")
            if state.startswith("partial"):
                print(f"    {last_progress_line(d / 'train.log')}")
        return

    keep_awake()

    log(f"queue  {len(jobs)} runs, {args.workers} at a time, {args.threads} threads each", log_path)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda job: train(job, args, log_path), jobs))

    for layout in args.layouts:
        planned = [job for job in jobs if job[0] == layout]
        if all(is_finished(*job) for job in planned):
            evaluate(layout, args, log_path)
        else:
            log(f"skip   eval {layout} (some runs did not finish)", log_path)

    failed = sum(not ok for ok in results)
    log(f"queue  finished: {len(jobs) - failed}/{len(jobs)} runs OK", log_path)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
