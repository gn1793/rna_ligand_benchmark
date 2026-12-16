"""Run the matched RNA-MSA and 20-sample co-folding experiments."""

import argparse
from collections import Counter
from copy import deepcopy
import csv
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from rl_infer import write_json


ROOT = Path(__file__).resolve().parents[1]
BASE_DATA = ROOT / "data" / "rl_benchmark"
DATA = ROOT / "data" / "rl_benchmark_msa"
RESULTS = ROOT / "results" / "rl_benchmark_msa"
PILOTS = ("8CF2_C", "8KHH_C", "9J9X_IA")
PRIMARY = ("af3_query_4x5", "af3_msa_4x5", "boltz2_query_4x5")
SEED_LAYOUT = ("af3_query_1x20", "af3_msa_1x20", "boltz2_query_1x20")
STEP_SCALE = ("boltz2_query_4x5_scale_1_2",)
FOUR_SEEDS = (42, 43, 44, 45)
SAMPLE_COUNT = 20


def read_json(path):
    return json.loads(path.read_text())


def validate_msa_payload(baseline, treatment):
    input_with_msa = deepcopy(treatment)
    for item in input_with_msa["sequences"]:
        if "rna" in item:
            rna = item["rna"]
            if not rna["unpairedMsa"].startswith(">"):
                raise ValueError("RNA treatment input is missing A3M")
            rna["unpairedMsa"] = ""
    if baseline != input_with_msa:
        raise ValueError("RNA treatment changes fields beyond unpairedMsa")


def pilot_failures(jobs, scores, references, seed_layouts):
    by_reference = {(row["arm"], row["pose_id"]): row for row in scores}
    failures = []
    for arm, seeds in seed_layouts.items():
        expected_seeds = {seed: SAMPLE_COUNT // len(seeds) for seed in seeds}
        for input_id, poses in references.items():
            job = jobs.get(arm, {}).get(input_id, {})
            if job.get("state") != "complete":
                state = job.get("state", "missing")
                reason = job.get("reason") or "no completed prediction"
                failures.append(f"{arm}/{input_id} {state}: {reason}")
                continue
            samples = job["samples"]
            if [int(item["rank"]) for item in samples] != list(range(1, SAMPLE_COUNT + 1)):
                failures.append(f"{arm}/{input_id} must have 20 native confidence ranks")
            if Counter(int(item["seed"]) for item in samples) != expected_seeds:
                failures.append(f"{arm}/{input_id} unexpected seed/sample layout")
            for pose in poses:
                row = by_reference.get((arm, pose), {})
                if row.get("top1_score_status") != "scored" or int(
                    row.get("best_of_20_scored_samples") or 0
                ) != SAMPLE_COUNT:
                    failures.append(f"{arm}/{input_id}/{pose} needs all 20 samples scored")
    return failures


AF3_MSA_PROBE = """
import json
from pathlib import Path
import sys

from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.data import featurisation

ccd = chemical_components.Ccd()
for record in json.load(sys.stdin):
    inputs = [next(iter(folding_input.load_fold_inputs_from_path(Path(path))))
              for path in (record["baseline"], record["treatment"])]
    counts = []
    for fold_input in inputs:
        example, = featurisation.featurise_input(fold_input, ccd, buckets=None)
        counts.append(int(example["num_alignments"]))
    result = dict(record, query_feature_rows=counts[0], msa_feature_rows=counts[1])
    print("RL_MSA_PROBE=" + json.dumps(result), flush=True)
"""


def verify_msa_features(af3_python):
    manifest = read_json(DATA / "msa_manifest.json")
    records = []
    for input_id in PILOTS:
        base = BASE_DATA / "inputs" / "af3" / f"{input_id}.json"
        enriched = DATA / "msa_inputs" / f"{input_id}.json"
        entry = manifest["inputs"][input_id]
        if entry["state"] != "ready":
            raise RuntimeError(f"{input_id} has no validated MSA input: {entry.get('reason')}")
        validate_msa_payload(read_json(base), read_json(enriched))
        records.append({
            "input_id": input_id, "baseline": str(base), "treatment": str(enriched),
            "homolog_counts": [chain["homolog_count"] for chain in entry["chains"]],
        })
    result = subprocess.run(
        [af3_python, "-u", "-c", AF3_MSA_PROBE], cwd=ROOT,
        input=json.dumps(records), capture_output=True, text=True, check=False,
    )
    (RESULTS / "msa_feature_validation.log").write_text(result.stdout + "\n" + result.stderr)
    result.check_returncode()
    checked = [
        json.loads(line.removeprefix("RL_MSA_PROBE="))
        for line in result.stdout.splitlines() if line.startswith("RL_MSA_PROBE=")
    ]
    write_json(RESULTS / "msa_feature_validation.json", checked)
    added_homologs = [row for row in checked if any(row["homolog_counts"])]
    if len(checked) != len(records) or not added_homologs or any(
        row["msa_feature_rows"] <= row["query_feature_rows"] for row in added_homologs
    ):
        raise RuntimeError("Installed AF3 did not confirm the expected MSA feature increase")
    return checked


def verify_runs(arms, report_name, input_ids, *, required=True):
    with (RESULTS / "reference_scores.csv").open(newline="") as infile:
        scores = list(csv.DictReader(infile))
    prepared = read_json(BASE_DATA / "prepared.json")
    references = {
        row["id"]: row["poses"] for row in prepared["inputs"] if row["id"] in input_ids
    }
    jobs = {
        arm: {
            input_id: read_json(status) for input_id in input_ids
            if (status := RESULTS / arm / input_id / "status.json").is_file()
        } for arm in arms
    }
    seed_layouts = {arm: (42,) if arm in SEED_LAYOUT else FOUR_SEEDS for arm in arms}
    failures = pilot_failures(jobs, scores, references, seed_layouts)
    write_json(RESULTS / report_name, {
        "passed": not failures, "failures": failures, "inputs": references, "arms": list(arms),
    })
    if failures and required:
        raise RuntimeError(f"{len(failures)} run checks failed. See {RESULTS / report_name}")
    return not failures


def eligible_inputs():
    prepared = read_json(BASE_DATA / "prepared.json")
    availability = read_json(BASE_DATA / "model_inputs.json")["inputs"]
    return [
        row["id"] for row in prepared["inputs"]
        if all(availability[row["id"]][model]["state"] == "ready" for model in ("af3", "boltz2"))
    ]


def command(python, module, *options):
    return [python, "-u", str(ROOT / "src" / f"{module}.py"), *options]


def run(python, module, *options, check=True):
    return subprocess.run(command(python, module, *options), cwd=ROOT, check=check).returncode


def infer(arms, ids=()):
    select = ("--ids", *ids) if ids else ()
    # Wait for a native job already holding the shared GPU lock.
    gpu_lock = ROOT / "results" / "rl_benchmark" / ".inference.lock"
    if gpu_lock.is_file():
        with gpu_lock.open("rb") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
    return run(sys.executable, "rl_msa_infer", "--arms", *arms, *select, check=False)


def require_primary_pilot():
    pilot = RESULTS / "pilot_validation.json"
    if not pilot.is_file() or not read_json(pilot).get("passed"):
        raise RuntimeError("Run the primary pilot before expanding the experiment.")


def run_main(af3_python, score_python, db_options):
    require_primary_pilot()
    targets = eligible_inputs()
    # CPU-only RNA search can overlap with a single native GPU inference driver.
    with (RESULTS / "msa_prepare.log").open("a") as log:
        with subprocess.Popen(
            command(af3_python, "rl_msa_prepare", *db_options, "--query-jobs", "3"), cwd=ROOT,
            stdout=log, stderr=subprocess.STDOUT,
        ) as preparation:
            query_status = infer((PRIMARY[0], PRIMARY[2]), targets)
            attempted = set(PILOTS)
            while preparation.poll() is None:
                states = read_json(DATA / "msa_manifest.json")["inputs"]
                ready = [
                    input_id for input_id, state in states.items()
                    if state["state"] == "ready" and input_id not in attempted
                ]
                if ready:
                    infer((PRIMARY[1],), ready)
                    attempted.update(ready)
                else:
                    try:
                        preparation.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        continue
            preparation_status = preparation.returncode
    msa_status = infer((PRIMARY[1],), targets)
    run(score_python, "rl_msa_score")
    verified = verify_runs(PRIMARY, "primary_validation.json", targets, required=False)
    return int(bool(query_status or preparation_status or msa_status or not verified))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = ("all", "prepare", "pilot", "main", "sensitivity", "score")
    parser.add_argument("--stage", choices=stages, default="all")
    parser.add_argument("--db-dir", type=Path, help="Override the location of the three AF3 RNA databases")
    args = parser.parse_args()
    detected = subprocess.check_output(command(sys.executable, "rl_infer", "--discover"), cwd=ROOT)
    models = json.loads(detected)["models"]
    af3_python = models["af3"]["python"]
    score_python = models["boltz2"]["python"]
    db_options = ["--db-dir", str(args.db_dir)] if args.db_dir else []
    RESULTS.mkdir(parents=True, exist_ok=True)

    if args.stage == "prepare":
        return run(af3_python, "rl_msa_prepare", *db_options)
    if args.stage in {"all", "pilot"}:
        run(af3_python, "rl_msa_prepare", *db_options, "--query-jobs", "3", "--ids", *PILOTS)
        verify_msa_features(af3_python)
        infer(PRIMARY, PILOTS)
        run(score_python, "rl_msa_score")
        verify_runs(PRIMARY, "pilot_validation.json", PILOTS)
    main_status = 0
    if args.stage in {"all", "main"}:
        main_status = run_main(af3_python, score_python, db_options)
        if args.stage == "main":
            return main_status
    if args.stage in {"all", "sensitivity"}:
        require_primary_pilot()
        for arms, report in (
            (SEED_LAYOUT, "seed_layout_validation.json"),
            (STEP_SCALE, "step_scale_validation.json"),
        ):
            infer(arms, PILOTS)
            run(score_python, "rl_msa_score")
            if not verify_runs(arms, report, PILOTS, required=False):
                main_status = 1
    if args.stage == "score":
        return run(score_python, "rl_msa_score")
    return main_status


if __name__ == "__main__":
    sys.exit(main())
