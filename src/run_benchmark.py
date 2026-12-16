"""Run a larger matched RNA–ligand sample budget for the three main conditions."""

import argparse
from collections import Counter
import fcntl
import json
from math import isfinite
import os
from pathlib import Path
import shlex
import subprocess
import sys

from rl_infer import ROOT, now, read_json, write_json
from rl_msa_benchmark import PRIMARY, eligible_inputs


SAMPLES_PER_SEED = 5
PILOT_ID = "8KHH_C"
PILOT_END = 46


def pool_issue(job, through=None, *, budget=200):
    seeds = tuple(range(42, 42 + budget // SAMPLES_PER_SEED))
    if through is None:
        through = seeds[-1]
    if not job:
        return "missing job status"
    state = job.get("state")
    if through == seeds[-1] and state != "complete":
        return f"job state is {state}, expected complete"
    if through < seeds[-1] and state not in {"pending", "complete"}:
        return f"job state is {state}, expected usable saved samples"
    protocol = job.get("protocol", {})
    if (protocol.get("seeds") != list(seeds) or protocol.get("candidate_budget") != budget
            or protocol.get("diffusion_samples_per_seed") != SAMPLES_PER_SEED):
        return "saved generation protocol differs"
    try:
        samples = job["samples"]
        counts = Counter(row["seed"] for row in samples)
        if (set(counts) - set(seeds) or set(counts.values()) != {SAMPLES_PER_SEED}
                or not {seed for seed in seeds if seed <= through} <= counts.keys()):
            return "missing or unexpected seeds in saved samples"
        if len({row["sample_id"] for row in samples}) != len(samples):
            return "duplicate sample identifier"
        if [row["rank"] for row in samples] != list(range(1, len(samples) + 1)):
            return "global sample ranks are missing, duplicated, or out of order"
        ordered = sorted(samples, key=lambda row: (-row["confidence"], row["seed"], row["native_rank"]))
        if ordered != samples or not all(isfinite(row["confidence"]) for row in samples):
            return "samples do not follow finite native confidence ranks"
        if set((row["seed"], row["native_rank"]) for row in samples) != {
            (seed, rank) for seed in counts for rank in range(SAMPLES_PER_SEED)
        }:
            return "duplicate or missing native ranks within a seed"
    except (KeyError, TypeError, ValueError):
        return "invalid sample metadata"
    return None


def command(python, module, *options):
    return [python, "-u", str(ROOT / "src" / f"{module}.py"), *options]


def run(python, module, lock_fd, *options):
    arguments = command(python, module, *options)
    print(f"{now()} {shlex.join(arguments)}", flush=True)
    return subprocess.run(arguments, cwd=ROOT, pass_fds=(lock_fd,)).returncode


def job_status(results, arm, input_id):
    return read_json(results / arm / input_id / "status.json", {})


def process_info(pid):
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, PermissionError, IndexError):
        return None
    return {"pid": pid, "start_ticks": fields[19], "live": fields[0] != "Z"}


def current_status(inputs, results, budget):
    data = read_json(results / "workflow_status.json", {})
    worker = process_info(data["pid"]) if "pid" in data else None
    running = bool(worker and worker["live"] and worker["start_ticks"] == data.get("start_ticks"))
    result = {"workflow": data, "workflow_process_alive": running, "arms": {}}
    for arm in PRIMARY:
        states, candidates, jobs = Counter(), 0, []
        for input_id in inputs:
            job = job_status(results, arm, input_id)
            state = job.get("state", "not_started")
            states[state] += 1
            candidates += len(job.get("samples", []))
            if state == "running" and job.get("attempts"):
                latest = job["attempts"][-1]
                jobs.append({"input_id": input_id, "seeds": latest["seeds"], "log": latest["log"]})
        result["arms"][arm] = {
            "planned_inputs": len(inputs), "states": dict(states),
            "saved_candidates": candidates, "planned_candidates": len(inputs) * budget,
            "native_jobs": jobs if running else [],
        }
    print(json.dumps(result, indent=2))


def workflow(inputs, args, lock_fd, results):
    budget = args.budget
    identity = process_info(os.getpid())
    if identity is None:
        raise RuntimeError("Cannot identify the current workflow process")
    availability = {"arm_count": len(PRIMARY), "input_count": len(inputs), "candidates_per_input": budget}
    status = {"pid": identity["pid"], "start_ticks": identity["start_ticks"],
              "started_at": now(), **availability}

    def record(stage, **details):
        status.update(stage=stage, updated_at=now(), **details)
        write_json(results / "workflow_status.json", status)

    record("initializing")
    try:
        if not args.score_only:
            errors = {}
            record("pilot")
            for arm in PRIMARY:
                if not pool_issue(job_status(results, arm, PILOT_ID), through=PILOT_END, budget=budget):
                    continue
                code = run(sys.executable, "rl_msa_infer", lock_fd, "--budget", str(budget),
                           "--arms", arm, "--ids", PILOT_ID, "--through-seed", str(PILOT_END))
                problem = pool_issue(job_status(results, arm, PILOT_ID), through=PILOT_END, budget=budget)
                if code or problem:
                    errors[arm] = {"returncode": code, "problem": problem}
            if errors:
                print(f"Pilot outcomes requiring a full-run retry: {errors}", flush=True)
            record("inference", pilot_errors=errors)
            code = run(sys.executable, "rl_msa_infer", lock_fd, "--budget", str(budget),
                       "--af3-batch-size", str(args.af3_batch_size))
            record("inference_finished", inference_status=code)

        issues = {arm: {} for arm in PRIMARY}
        for arm in PRIMARY:
            for input_id in inputs:
                if issue := pool_issue(job_status(results, arm, input_id), budget=budget):
                    issues[arm][input_id] = issue
        completed = {arm: len(inputs) - len(issues[arm]) for arm in PRIMARY}
        record("scoring", completed=completed, generation_issues=issues)
        installation = json.loads(subprocess.check_output(
            command(sys.executable, "rl_infer", "--discover"), cwd=ROOT,
        ))
        score_python = installation["models"]["boltz2"]["python"]
        code = run(score_python, "score_candidates", lock_fd, "--budget", str(budget))
        validation = read_json(results / "validation_counts.json", {})
        validated = (
            validation.get("state") == "complete"
            and validation.get("candidate_budget") == budget
            and set(validation.get("arms", {})) == set(PRIMARY)
        )
        if all(not errors for errors in issues.values()) and code == 0 and validated:
            record("complete", scoring_status=code, verified_result=True)
            return 0
        record("incomplete", scoring_status=code, verified_result=False)
        return 1
    except (KeyError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        record("incomplete", reason=str(exc))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--status", action="store_true", help="Read saved candidate counts and live workflow")
    action.add_argument("--score-only", action="store_true", help="Score available pools without GPU inference")
    parser.add_argument("--budget", type=int, choices=(50, 200), default=50, help="Total samples per input and condition (default: 50)")
    parser.add_argument("--af3-batch-size", type=int, default=12)
    args = parser.parse_args()
    results = ROOT / "results" / f"rl_benchmark_{args.budget}"
    inputs = eligible_inputs()
    if not inputs or PILOT_ID not in inputs:
        parser.error("The original validated benchmark inputs are missing")
    if args.status:
        current_status(inputs, results, args.budget)
        return 0
    if args.af3_batch_size < 1:
        parser.error("--af3-batch-size must be positive")
    results.mkdir(parents=True, exist_ok=True)
    with (results / ".workflow.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"A {args.budget}-candidate workflow is already running. See --status.\n")
        return workflow(inputs, args, lock.fileno(), results)


if __name__ == "__main__":
    sys.exit(main())
