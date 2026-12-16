"""Prepare, run, verify, and resume the RNA–ligand co-folding benchmark."""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "rl_benchmark"
RESULTS = ROOT / "results" / "rl_benchmark"
PILOT_POSES = ("8FZA/C", "8FZA/F", "8QMH/E")
MODELS = ("af3", "boltz2")


def run(python, module, *arguments, check=True):
    command = [python, "-u", str(ROOT / "src" / f"{module}.py"), *arguments]
    return subprocess.run(command, cwd=ROOT, check=check).returncode


def discover():
    result = subprocess.run(
        [sys.executable, str(ROOT / "src" / "rl_infer.py"), "--discover"],
        cwd=ROOT, check=True, text=True, capture_output=True,
    )
    return json.loads(result.stdout)["models"]


def prepare(models):
    python = models["boltz2"]["python"]
    availability_options = []
    if "error" not in models["af3"]:
        availability_options.extend(("--af3-python", models["af3"]["python"]))
    if "error" not in models["boltz2"]:
        availability_options.extend(("--boltz-cache", models["boltz2"]["cache"]))
    run(python, "rl_prepare")
    run(python, "rl_inputs", *availability_options)


def pilot_ids():
    prepared = json.loads((DATA / "prepared.json").read_text())
    from_pose = {
        pose: entry["id"] for entry in prepared["inputs"] for pose in entry["poses"]
    }
    return list(dict.fromkeys(from_pose[pose] for pose in PILOT_POSES if pose in from_pose))


def verify_pilot():
    by_model = {model: {"verified": [], "unavailable": [], "errors": []} for model in MODELS}
    with (RESULTS / "reference_scores.csv").open(newline="") as infile:
        rows = {(row["pose_id"], row["model"]): row for row in csv.DictReader(infile)}
    with (RESULTS / "self_checks.csv").open(newline="") as infile:
        self_checks = {row["pose_id"]: row for row in csv.DictReader(infile)}
    for pose in PILOT_POSES:
        for model, summary in by_model.items():
            row = rows.get((pose, model), {})
            state = row.get("model_state")
            if state == "complete" and int(row.get("best_of_5_scored_samples") or 0) == 5:
                if row.get("top1_score_status") == "scored":
                    summary["verified"].append(pose)
                    continue
            detail = {"pose_id": pose, "state": state or "missing"}
            detail["reason"] = row.get("model_reason") or row.get("top1_score_reason")
            if state in {"unsupported", "failed", "unavailable", "unresolved_input", "missing_input"}:
                summary["unavailable"].append(detail)
            else:
                summary["errors"].append(detail)
    invalid_references = [
        pose for pose in PILOT_POSES
        if self_checks.get(pose, {}).get("state") == "failed"
    ]
    passed = not invalid_references and any(s["verified"] for s in by_model.values()) and all(
        not s["errors"] for s in by_model.values()
    )
    (RESULTS / "pilot_validation.json").write_text(
        json.dumps({
            "passed": passed, "models": by_model, "failed_reference_self_checks": invalid_references,
        }, indent=2) + "\n"
    )
    if not passed:
        raise SystemExit(f"Pilot verification incomplete. See {RESULTS / 'pilot_validation.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("all", "prepare", "pilot", "infer", "score"), default="all",
        help="Select a stage for an existing benchmark. The default verifies and resumes prior work.",
    )
    parser.add_argument(
        "--af3-batch-size", type=int, default=16,
        help="Number of AF3 inputs to submit per native process. Inference remains serial on the GPU.",
    )
    args = parser.parse_args()
    models = discover()
    if "python" not in models["boltz2"]:
        parser.error(f"Cannot locate benchmark Python dependencies: {models['boltz2'].get('error')}")
    python = models["boltz2"]["python"]
    if args.stage in {"all", "prepare"}:
        prepare(models)
        if args.stage == "prepare":
            return 0
    if args.stage in {"all", "pilot"}:
        selected = pilot_ids()
        if not selected:
            raise SystemExit("No pilot inputs could be resolved against the manifest.")
        run(sys.executable, "rl_infer", "--ids", *selected, check=False)
    if args.stage in {"all", "pilot", "infer"}:
        run(python, "rl_score")
        verify_pilot()
    if args.stage in {"all", "infer"}:
        inference_rc = run(
            sys.executable, "rl_infer", "--af3-batch-size", str(args.af3_batch_size), check=False,
        )
        run(python, "rl_score")
        return inference_rc
    if args.stage == "score":
        run(python, "rl_score")
    return 0


if __name__ == "__main__":
    sys.exit(main())
