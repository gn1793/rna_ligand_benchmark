"""Score the three matched RNA co-folding arms at 50 or 200 candidates."""

import argparse
from collections import Counter
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np

from rl_infer import write_json
from rl_msa_infer import MAIN_ARMS, arms_for_budget, global_rank
from rl_msa_score import BASE_FIELDS, SCORE_FIELDS, msa_metadata, provenance_error
from rl_score import (
    check_reference,
    load_job,
    load_ligand,
    rate,
    read_json,
    score_samples,
    score_structure,
    write_csv,
    write_markdown,
)


DEFAULT_BUDGET = 50
TERMINAL_ERRORS = {"failed", "unsupported", "unavailable", "missing_input", "invalid_status", "stale_input"}
LABELS = {
    "af3_query_4x5": "AF3 query-only",
    "af3_msa_4x5": "AF3 with RNA MSA",
    "boltz2_query_4x5": "Boltz-2 query-only",
}


def pool_problem(name, ident, arm, job):
    if (job.get("arm"), job.get("input_id")) != (name, ident):
        return "Native job identity differs from its planned arm or input"
    reported_protocol = job.get("protocol") or {}
    mismatches = [key for key, value in arm.protocol.items() if reported_protocol.get(key) != value]
    if mismatches:
        return "Native job protocol differs for " + ", ".join(mismatches)
    candidates = job["samples"]
    budget = len(arm.seeds) * arm.count
    if [int(sample["rank"]) for sample in candidates] != list(range(1, budget + 1)):
        return f"Expected native global ranks 1–{budget}"
    native = {(sample.get("seed"), sample.get("native_rank")) for sample in candidates}
    expected = {(seed, rank) for seed in arm.seeds for rank in range(arm.count)}
    if native != expected:
        return "Unexpected seed or rank within seed"
    for key in ("sample_id", "cif"):
        values = [sample.get(key) for sample in candidates]
        if any(not value for value in values) or len(set(values)) != budget:
            return f"Missing or duplicate candidate {key}"
    try:
        confidence = [float(sample["confidence"]) for sample in candidates]
        if not all(isfinite(value) for value in confidence):
            return "Native confidence scores must be finite"
        ranked = global_rank(
            [dict(sample, confidence=value) for sample, value in zip(candidates, confidence, strict=True)],
            arm.seeds,
        )
    except (KeyError, ValueError, TypeError):
        return "Missing or invalid native confidence values"
    if [sample["sample_id"] for sample in ranked] != [sample["sample_id"] for sample in candidates]:
        return "Native ranks disagree with global confidence and the seed/rank tie-break"
    return ""


def evaluate_candidates(root, job, item, model, ligand, ligand_error, references, checks, budget):
    by_pose = {pose: [] for pose in item["poses"]}
    bad_candidates = []
    verified_seeds = set()
    n_verified = 0
    for sample, prediction, parse_error in score_samples(
        root, job, item, model, ligand, ligand_error, sample_count=budget
    ):
        if prediction is None:
            bad_candidates.append(f"rank {sample['rank']} ({parse_error})")
        else:
            n_verified += 1
            verified_seeds.add(sample["seed"])
        for pose in by_pose:
            result = {**sample, "pose_id": pose}
            try:
                if prediction is None:
                    raise ValueError(parse_error)
                if checks[pose]["state"] != "passed":
                    raise ValueError(checks[pose]["reason"])
                result.update(score_structure(prediction, references[pose], ligand))
                result["score_status"] = "scored"
            except (KeyError, ValueError, TypeError, np.linalg.LinAlgError) as error:
                result.update(score_status="unscorable", score_reason=str(error))
            by_pose[pose].append(result)
    return by_pose, n_verified, len(verified_seeds), bad_candidates


def summarize_pose(base, pose, samples, budget):
    best_key = f"best_of_{budget}"
    scored = [sample for sample in samples if sample["score_status"] == "scored"]
    row = {**base, "pose_id": pose, f"{best_key}_scored_samples": len(scored)}
    if scored:
        best = min(scored, key=lambda sample: (sample["ligand_rmsd"], sample["rank"]))
        row.update(
            best_available_ligand_rmsd=best["ligand_rmsd"], best_available_rank=best["rank"],
            best_available_sample_id=best["sample_id"],
        )
    if not base["pool_verified"]:
        row.update(top1_score_status="incomplete_pool", top1_score_reason=base["pool_reason"])
        return row

    top1 = next(sample for sample in samples if sample["rank"] == 1)
    row.update(
        top1_score_status=top1["score_status"], top1_score_reason=top1.get("score_reason", ""),
        **{f"top1_{field}": top1.get(field) for field in SCORE_FIELDS},
    )
    if len(scored) == budget:
        row.update({f"{best_key}_{field}": best[field] for field in SCORE_FIELDS})
    return row


def aggregate_input(base, reference_rows, score_types):
    row = {
        **base, "n_references": len(reference_rows),
        "pose_ids": "|".join(ref["pose_id"] for ref in reference_rows),
    }
    for metric in score_types:
        value = f"{metric}_ligand_rmsd"
        scored = [ref for ref in reference_rows if ref.get(value) is not None]
        row[f"n_references_scored_{metric}"] = len(scored)
        if scored:
            best = min(scored, key=lambda ref: (ref[value], ref["pose_id"]))
            row[f"{metric}_pose_id"] = best["pose_id"]
            row.update({f"{metric}_{field}": best.get(f"{metric}_{field}") for field in SCORE_FIELDS})
    return row


def paired_rows(input_rows, arms, metric, homologs_only=False):
    left, right = (
        {row["input_id"]: row for row in input_rows if row["arm"] == arm and row.get(f"{metric}_ligand_rmsd") is not None}
        for arm in arms
    )
    return [
        (left[ident], right[ident]) for ident in sorted(left.keys() & right.keys())
        if not homologs_only or right[ident]["msa_has_homologs"] is True
    ]


def validation(input_rows, reference_rows, checks, arms, budget):
    reference_plan = arms[MAIN_ARMS[0]]
    best_key = f"best_of_{budget}"
    score_types = ("top1", best_key)
    evaluated = {}
    for arm in MAIN_ARMS:
        inputs = [row for row in input_rows if row["arm"] == arm]
        poses = [row for row in reference_rows if row["arm"] == arm]
        evaluated[arm] = {
            "planned_inputs": len(inputs), "expected_candidates": budget * len(inputs),
            "planned_reference_poses": len(poses),
            "model_states": Counter(row["model_state"] for row in inputs),
            "verified_full_pools": sum(row["pool_verified"] for row in inputs),
            "reported_candidates": sum(row["n_samples_reported"] for row in inputs),
            "verified_candidates": sum(row["n_candidates_verified"] for row in inputs),
            "scored_sample_pose_rows": sum(row[f"{best_key}_scored_samples"] for row in poses),
            "expected_sample_pose_rows": budget * len(poses),
            **{
                f"{metric}_scored_inputs": sum(row.get(f"{metric}_ligand_rmsd") is not None for row in inputs)
                for metric in score_types
            },
            **{
                f"{metric}_scored_poses": sum(row.get(f"{metric}_ligand_rmsd") is not None for row in poses)
                for metric in score_types
            },
        }
    complete = bool(input_rows) and all(
        row["verified_full_pools"] == row["planned_inputs"]
        and row["scored_sample_pose_rows"] == row["expected_sample_pose_rows"]
        for row in evaluated.values()
    )
    return {
        "state": "complete" if complete else "incomplete",
        "candidate_budget": budget, "seeds": list(reference_plan.seeds), "diffusion_samples_per_seed": reference_plan.count,
        "reference_self_checks_passed": sum(check["state"] == "passed" for check in checks.values()),
        "reference_self_checks_expected": len(checks),
        "arms": evaluated,
    }


def render_summary(input_rows, counts, excluded):
    budget = counts["candidate_budget"]
    best_key, best_label = f"best_of_{budget}", f"Best-of-{budget}"
    score_types = ("top1", best_key)
    seeds = counts["seeds"]
    report = [
        f"# {budget}-candidate RNA–ligand benchmark",
        "",
        f"Evaluation status is **{counts['state']}**. Each condition uses "
        f"{counts['diffusion_samples_per_seed']} diffusion samples from each of "
        f"{len(seeds)} seeds ({seeds[0]}–{seeds[-1]}). Each verified pool checks source provenance, exact "
        "candidate identities, the native global confidence rank, coordinate hashes, and RNA/ligand chemistry.",
        "",
        f"Reference self-checks passed for {counts['reference_self_checks_passed']}/"
        f"{counts['reference_self_checks_expected']} prepared poses.",
    ]
    if excluded:
        report.extend(["", "Exact-chemistry exclusions are " + ", ".join(excluded) + "."])
    report.extend([
        "",
        "| Condition | Planned inputs | Verified full pools | Reported candidates | Verified candidates | "
        f"Top-1 scored inputs | {best_label} scored inputs |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for arm, stats in counts["arms"].items():
        report.append(
            f"| {LABELS[arm]} | {stats['planned_inputs']} | {stats['verified_full_pools']} | "
            f"{stats['reported_candidates']}/{stats['expected_candidates']} | {stats['verified_candidates']} | "
            f"{stats['top1_scored_inputs']} | {stats[f'{best_key}_scored_inputs']} |"
        )

    report.extend([
        "",
        "## Scores for verified pools",
        "",
        "Success is ligand RMSD < 2 Å. The same whole-receptor RNA alignment, ligand symmetry "
        "correction, and reference selection are used for both metrics. An input with alternate "
        "experimental poses contributes its lowest ligand RMSD for each metric.",
        "",
        "| Condition | Metric | Scorable inputs | Success among scored | Median ligand RMSD (Å) |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for arm, label in LABELS.items():
        for metric, title in zip(score_types, ("Top-1", best_label), strict=True):
            scored = [
                row for row in input_rows if row["arm"] == arm and row.get(f"{metric}_ligand_rmsd") is not None
            ]
            successful = sum(row[f"{metric}_success"] for row in scored)
            middle = f"{median(row[f'{metric}_ligand_rmsd'] for row in scored):.3f}" if scored else "N/A"
            report.append(f"| {label} | {title} | {len(scored)} | {rate(successful, len(scored))} | {middle} |")

    report.extend([
        "",
        "## Paired comparisons",
        "",
        "| Comparison | Metric | Paired inputs | Left success | Right success | Left median RMSD (Å) | Right median RMSD (Å) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for label, pair, homologs_only in (
        ("AF3 query-only → AF3 MSA", MAIN_ARMS[:2], False),
        ("AF3 query-only → AF3 MSA, added homologs", MAIN_ARMS[:2], True),
        ("AF3 query-only → Boltz-2 query-only", (MAIN_ARMS[0], MAIN_ARMS[2]), False),
    ):
        for metric, title in zip(score_types, ("Top-1", best_label), strict=True):
            pairs = paired_rows(input_rows, pair, metric, homologs_only)
            n = len(pairs)
            successes = [rate(sum(rows[i][f"{metric}_success"] for rows in pairs), n) for i in (0, 1)]
            medians = [
                f"{median(rows[i][f'{metric}_ligand_rmsd'] for rows in pairs):.3f}" if pairs else "N/A"
                for i in (0, 1)
            ]
            report.append(f"| {label} | {title} | {n} | {' | '.join(successes + medians)} |")

    diagnostic = [
        row for row in input_rows if row["model_state"] in TERMINAL_ERRORS
        or (row["model_state"] == "complete" and not row["pool_verified"])
    ]
    if diagnostic:
        report.extend(["", "## Run and validation diagnostics", ""])
        for row in diagnostic:
            detail = row["pool_reason"].splitlines()[0]
            report.append(f"- {row['arm']} {row['input_id']} ({row['model_state']}). {detail}")
    report.extend([
        "",
        "Sample-level measurements and the best available candidate remain visible while a pool is partial. "
        f"Top-1 and {best_label} are published only after the entire candidate pool is verified.",
        "",
        "- [Per-reference scores](reference_scores.csv)",
        "- [Individual candidate scores](sample_scores.csv)",
        "- [Input scores and run status](input_comparison.csv)",
        "- [Validation counts](validation_counts.json)",
        "",
    ])
    return "\n".join(report)


def run(root, budget=DEFAULT_BUDGET):
    arms = arms_for_budget(budget)
    best_key = f"best_of_{budget}"
    score_types = ("top1", best_key)
    data = root / "data" / "rl_benchmark"
    results = root / "results" / f"rl_benchmark_{budget}"
    results.mkdir(parents=True, exist_ok=True)
    prepared = read_json(data / "prepared.json")
    baseline = read_json(data / "model_inputs.json")["inputs"]
    msa_file = root / "data" / "rl_benchmark_msa" / "msa_manifest.json"
    msa = read_json(msa_file) if msa_file.exists() else {}
    msa_inputs = msa.get("inputs", {})
    exact, excluded = [], []
    for item in prepared["inputs"]:
        if all(baseline.get(item["id"], {}).get(model, {}).get("state") == "ready" for model in ("af3", "boltz2")):
            exact.append(item)
        else:
            excluded.append(f"{item['id']} ({item['ligand_ccd']})")
    references = prepared["references"]
    ligands = {ccd: load_ligand(data, ccd) for ccd in {item["ligand_ccd"] for item in exact}}
    checks = {}
    for item in exact:
        ligand, ligand_error = ligands[item["ligand_ccd"]]
        for pose in item["poses"]:
            checks[pose] = check_reference(pose, references.get(pose), ligand, ligand_error or "Reference unavailable")

    input_rows, reference_rows = [], []
    counts_fields = ("n_samples_reported", "n_candidates_verified", "n_seeds_verified")

    def candidate_rows():
        for name, arm in arms.items():
            for item in exact:
                ident, ccd = item["id"], item["ligand_ccd"]
                active = msa_inputs.get(ident, {}) if arm.external_msa else baseline[ident][arm.model]
                job = load_job(results / name / ident)
                if job["state"] == "not_started" and active.get("state") == "failed":
                    job.update(state="missing_input", reason=active.get("reason") or "MSA preparation failed")
                reported = len(job["samples"])
                if reported:
                    error = provenance_error(root, job, active, msa.get("queries", {}) if arm.external_msa else None)
                    if error:
                        job.update(state="stale_input", reason=error, samples=[])
                ligand, ligand_error = ligands[ccd]
                by_pose, checked, seeds, bad = evaluate_candidates(
                    root, job, item, arm.model, ligand, ligand_error, references, checks, budget
                )
                if job["state"] == "complete":
                    reason = pool_problem(name, ident, arm, job)
                    if not reason and bad:
                        reason = "Candidate validation failed for " + ", ".join(bad)
                else:
                    reason = job.get("reason") or f"Model job state is {job['state']}"
                base = {
                    "arm": name, "model": arm.model, "input_id": ident, "ligand_ccd": ccd,
                    "model_state": job["state"], "model_reason": job.get("reason", ""),
                    "pool_verified": not reason, "pool_reason": reason,
                    "n_samples_reported": reported, "n_candidates_verified": checked, "n_seeds_verified": seeds,
                    **msa_metadata(msa_inputs.get(ident, {})),
                }
                pose_rows = [summarize_pose(base, pose, samples, budget) for pose, samples in by_pose.items()]
                input_rows.append(aggregate_input(base, pose_rows, score_types))
                reference_rows.extend(pose_rows)
                for samples in by_pose.values():
                    for row in samples:
                        yield {**base, **row}

    write_csv(results / "sample_scores.csv", candidate_rows(), (
        *BASE_FIELDS, "pose_id", "score_status", "score_reason", *SCORE_FIELDS,
    ))
    write_csv(results / "reference_scores.csv", reference_rows, (
        *BASE_FIELDS, *counts_fields, "pose_id", "top1_score_status", "top1_score_reason",
        *(f"top1_{field}" for field in SCORE_FIELDS), f"{best_key}_scored_samples",
        *(f"{best_key}_{field}" for field in SCORE_FIELDS),
        "best_available_ligand_rmsd", "best_available_rank", "best_available_sample_id",
    ))
    write_csv(results / "input_comparison.csv", input_rows, (
        *BASE_FIELDS, *counts_fields, "n_references", "pose_ids",
        *(field for metric in score_types for field in (
            f"n_references_scored_{metric}", f"{metric}_pose_id", *(f"{metric}_{name}" for name in SCORE_FIELDS),
        )),
    ))
    counts = validation(input_rows, reference_rows, checks, arms, budget)
    write_json(results / "validation_counts.json", counts)
    write_markdown(results / "summary.md", render_summary(input_rows, counts, excluded))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--budget", type=int, choices=(50, 200), default=DEFAULT_BUDGET)
    args = parser.parse_args()
    result = run(args.root.resolve(), budget=args.budget)
    state = read_json(result / "validation_counts.json")["state"]
    print(f"{args.budget}-candidate score tables saved in {result}. Evaluation is {state}.")
    return 0 if state == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
