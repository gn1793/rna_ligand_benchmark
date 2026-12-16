"""Evaluate the matched 20-candidate RNA MSA and sampling benchmarks."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import median

import numpy as np

from rl_infer import hash_file
from rl_msa_infer import ARMS, MAIN_ARMS, PILOT_IDS, global_rank
from rl_msa_prepare import verify_a3m
from rl_score import (
    METRICS,
    check_reference,
    fit_rna,
    ligand_rmsd_after_fit,
    load_job,
    load_ligand,
    rate,
    read_json,
    reference_results,
    score_samples,
    write_csv,
    write_markdown,
)


BUDGET = 20
ARM_LABELS = {
    "af3_query_4x5": "AF3 query-only, 4 × 5",
    "af3_msa_4x5": "AF3 with RNA MSA, 4 × 5",
    "boltz2_query_4x5": "Boltz-2 query-only, 4 × 5",
    "af3_query_1x20": "AF3 query-only, 1 × 20",
    "af3_msa_1x20": "AF3 with RNA MSA, 1 × 20",
    "boltz2_query_1x20": "Boltz-2 query-only, 1 × 20",
    "boltz2_query_4x5_scale_1_2": "Boltz-2 query-only, 4 × 5, scale 1.2",
}
COMPARISONS = (
    ("af3_msa_effect", "comparable", "af3_query_4x5", "af3_msa_4x5"),
    ("af3_msa_effect", "homolog_added", "af3_query_4x5", "af3_msa_4x5"),
    ("af3_msa_effect", "query_only", "af3_query_4x5", "af3_msa_4x5"),
    ("query_cross_model", "comparable", "af3_query_4x5", "boltz2_query_4x5"),
    ("af3_query_seed_allocation", "pilot", "af3_query_4x5", "af3_query_1x20"),
    ("af3_msa_seed_allocation", "pilot", "af3_msa_4x5", "af3_msa_1x20"),
    ("boltz2_seed_allocation", "pilot", "boltz2_query_4x5", "boltz2_query_1x20"),
    ("boltz2_step_scale", "pilot", "boltz2_query_4x5", "boltz2_query_4x5_scale_1_2"),
)
SCORE_TYPES = (
    "top1", "best_of_20",
)
MSA_FIELDS = (
    "msa_state", "msa_reason", "msa_has_homologs", "msa_homolog_chains",
    "msa_min_chain_depth", "msa_max_chain_depth",
)
SAMPLE_FIELDS = ("rank", "sample_id", "seed", "native_rank", "cif", "confidence")
SCORE_FIELDS = (*SAMPLE_FIELDS, *METRICS)
BASE_FIELDS = (
    "arm", "model", "input_id", "ligand_ccd", "model_state", "model_reason",
    "pool_verified", "pool_reason", *MSA_FIELDS,
)
PAIR_METRICS = ("ligand_rmsd", "rna_c1_rmsd", "n_c1_pairs")
SCORING_ERRORS = (KeyError, ValueError, TypeError, np.linalg.LinAlgError)


def candidate_pair_score(moving, fixed, ligand):
    """Compare two predicted ligands in a coordinate frame fitted to their RNA."""
    rna_rmsd, rotation, translation, _, n_c1_pairs = fit_rna(moving["chains"], fixed["chains"])
    ligand_rmsd, _ = ligand_rmsd_after_fit(
        moving["ligand"], fixed["ligand"], ligand, rotation, translation,
    )
    return {"ligand_rmsd": ligand_rmsd, "rna_c1_rmsd": rna_rmsd, "n_c1_pairs": n_c1_pairs}


def msa_metadata(manifest_entry):
    chains = manifest_entry.get("chains") or []
    depths = [chain["depth"] for chain in chains if chain.get("depth") is not None]
    n_homolog_chains = sum((chain.get("homolog_count") or 0) > 0 for chain in chains)
    state = manifest_entry.get("state", "not_prepared")
    return {
        "msa_state": state,
        "msa_reason": manifest_entry.get("reason", ""),
        "msa_has_homologs": bool(n_homolog_chains) if state == "ready" else None,
        "msa_homolog_chains": n_homolog_chains,
        "msa_min_chain_depth": min(depths, default=None),
        "msa_max_chain_depth": max(depths, default=None),
    }


def pool_problem(arm, input_id, job, parsed):
    if job["state"] != "complete":
        return job.get("reason") or f"Model job state is {job['state']}"
    if job.get("arm", arm) != arm or job.get("input_id", input_id) != input_id:
        return "Native job identity differs from its planned arm or input"
    expected_ranks = list(range(1, BUDGET + 1))
    candidates = job["samples"]
    if [int(sample["rank"]) for sample in candidates] != expected_ranks:
        return f"Expected native global ranks 1–{BUDGET}"
    arm_spec = ARMS[arm]
    protocol = job.get("protocol") or {}
    mismatches = [
        key for key, value in arm_spec.protocol.items() if protocol.get(key) != value
    ]
    if mismatches:
        return "Native job protocol differs for " + ", ".join(mismatches)
    native_ids = {(sample.get("seed"), sample.get("native_rank")) for sample in candidates}
    expected_ids = {(seed, rank) for seed in arm_spec.seeds for rank in range(arm_spec.count)}
    if native_ids != expected_ids:
        return "Unexpected native per-seed ranks for the assigned seed layout"
    sample_names = [sample.get("sample_id") for sample in candidates]
    if any(not name for name in sample_names) or len(set(sample_names)) != BUDGET:
        return "Expected a unique sample identifier for every candidate"
    try:
        confidence = np.asarray([sample["confidence"] for sample in candidates], dtype=float)
        if not np.isfinite(confidence).all():
            return "Native confidence scores must be finite"
        by_confidence = global_rank(
            [dict(sample, confidence=value) for sample, value in zip(candidates, confidence, strict=True)],
            arm_spec.seeds,
        )
        if [sample["sample_id"] for sample in by_confidence] != sample_names:
            return "Native global ranks do not follow confidence and the declared tie-break order"
    except (KeyError, ValueError, TypeError):
        return "Missing or invalid native confidence values in the candidate pool"
    invalid = [f"rank {row['rank']} ({error})" for row, prediction, error in parsed if prediction is None]
    return f"Candidate validation failed for {', '.join(invalid)}" if invalid else ""


def aggregate_input(base, item, references, sample_count):
    row = {
        **base, "sample_budget": BUDGET, "n_samples_reported": sample_count,
        "n_references": len(item["poses"]), "pose_ids": "|".join(item["poses"]),
    }
    for metric in SCORE_TYPES:
        rmsd = f"{metric}_ligand_rmsd"
        scored = [ref for ref in references if ref.get(rmsd) is not None]
        row[f"n_references_scored_{metric}"] = len(scored)
        if scored:
            best = min(scored, key=lambda ref: (ref[rmsd], ref["pose_id"]))
            row[f"{metric}_pose_id"] = best["pose_id"]
            row.update({f"{metric}_{f}": best.get(f"{metric}_{f}") for f in SCORE_FIELDS})
    return row


def diversity_results(base, parsed, ligand):
    candidates = [(sample, coords) for sample, coords, _ in parsed if coords is not None]
    summary = {
        **base, "sample_budget": BUDGET, "n_available_samples": len(candidates),
        "n_expected_pairs": BUDGET * (BUDGET - 1) // 2,
    }
    pairs = []
    for (sample_a, moving), (sample_b, fixed) in combinations(candidates, 2):
        pair = {**base}
        for suffix, sample in (("a", sample_a), ("b", sample_b)):
            pair.update({f"{field}_{suffix}": sample[field] for field in ("rank", "sample_id", "seed")})
        try:
            pair.update(candidate_pair_score(moving, fixed, ligand))
            pair["score_status"] = "scored"
        except SCORING_ERRORS as error:
            pair.update(score_status="unscorable", score_reason=str(error))
        pairs.append(pair)

    observed = [pair for pair in pairs if pair["score_status"] == "scored"]
    summary["n_scored_pairs"] = len(observed)
    for metric in ("ligand_rmsd", "rna_c1_rmsd"):
        if observed:
            q25, q50, q75 = np.quantile([pair[metric] for pair in observed], [0.25, 0.5, 0.75])
            summary.update({f"{metric}_q25": q25, f"{metric}_median": q50, f"{metric}_q75": q75})
    return summary, pairs


def paired_differences(input_results):
    by_arm = defaultdict(dict)
    for row in input_results:
        by_arm[row["arm"]][row["input_id"]] = row
    for name, subset, left_arm, right_arm in COMPARISONS:
        left_by_input, right_by_input = by_arm[left_arm], by_arm[right_arm]
        for ident in sorted(left_by_input.keys() & right_by_input.keys()):
            left, right = left_by_input[ident], right_by_input[ident]
            has_homologs = right["msa_has_homologs"]
            if subset == "homolog_added" and has_homologs is not True:
                continue
            if subset == "query_only" and has_homologs is not False:
                continue
            row = {
                "comparison": name, "subset": subset, "input_id": ident,
                "left_arm": left_arm, "right_arm": right_arm,
                "left_state": left["model_state"], "right_state": right["model_state"],
                **{field: right[field] for field in MSA_FIELDS},
            }
            for metric in SCORE_TYPES:
                for field in ("ligand_rmsd", "success", "pose_id"):
                    key = f"{metric}_{field}"
                    row[f"{metric}_left_{field}"] = left.get(key)
                    row[f"{metric}_right_{field}"] = right.get(key)
                lhs, rhs = row[f"{metric}_left_ligand_rmsd"], row[f"{metric}_right_ligand_rmsd"]
                if lhs is not None and rhs is not None:
                    row[f"{metric}_delta_ligand_rmsd"] = rhs - lhs
            yield row


def clustered_success_interval(pairs, metric, receptor_groups):
    groups = defaultdict(list)
    for row in pairs:
        result = int(row[f"{metric}_right_success"]) - int(row[f"{metric}_left_success"])
        groups[receptor_groups[row["input_id"]]].append(result)
    if len(groups) < 2:
        return None
    sums = np.asarray([sum(group) for group in groups.values()])
    counts = np.asarray([len(group) for group in groups.values()])
    draws = np.random.default_rng(42).integers(len(groups), size=(10000, len(groups)))
    deltas = 100 * sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return tuple(np.quantile(deltas, [0.025, 0.975]))


def render_summary(inputs, exclusions, coverages, rows, comparisons, diversity, self_checks, features):
    lines = [
        "# RNA MSA and 20-candidate sampling benchmark",
        "",
        f"The main comparison planned {len(inputs)} chemically supported inputs per arm and "
        f"{len(inputs) * BUDGET} candidate structures per arm. Sensitivity runs use "
        f"{', '.join(PILOT_IDS)}. Predictions and scores from the original benchmark are kept in its "
        "original results directory.",
    ]
    if exclusions:
        lines.extend([
            "",
            "Chemical input exclusions are " + ", ".join(
                f"{row['id']} ({row['ligand_ccd']})" for row in exclusions
            ) + ".",
        ])
    ready = [row for row in coverages if row["msa_state"] == "ready"]
    positive = sum(row["msa_has_homologs"] is True for row in ready)
    msa_failed = sum(row["msa_state"] == "failed" for row in coverages)
    msa_pending = len(inputs) - len(ready) - msa_failed
    checks = Counter(row["state"] for row in self_checks)
    lines.extend([
        "",
        f"MSA preparation finished for {len(ready)}/{len(inputs)} inputs. At least one RNA chain "
        f"gained homologs in {positive} inputs. The other {len(ready) - positive} ready inputs "
        f"contained query-only alignments. Preparations failed for {msa_failed} inputs and "
        f"{msa_pending} were pending.",
        "",
        f"Experimental self-checks passed for {checks['passed']}/{len(self_checks)} reference poses.",
        "",
        "## Execution and scores",
        "",
        "| Arm | Planned | Complete | Verified pools | Terminal failures | Pending | "
        "Candidates reported | Top-1 scorable | Top-1 success / planned | Best-of-20 scorable | "
        "Best-of-20 success / planned |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    terminal = {"failed", "unsupported", "unavailable", "missing_input", "invalid_status"}
    for arm in ARMS:
        arm_rows = [row for row in rows if row["arm"] == arm]
        total = len(arm_rows)
        complete = sum(row["model_state"] == "complete" for row in arm_rows)
        verified = sum(row["pool_verified"] for row in arm_rows)
        failures = sum(row["model_state"] in terminal for row in arm_rows)
        pending = total - complete - failures
        candidates = sum(row["n_samples_reported"] for row in arm_rows)
        scores = [
            (sum(row.get(f"{metric}_ligand_rmsd") is not None for row in arm_rows),
             sum(row.get(f"{metric}_success") is True for row in arm_rows))
            for metric in SCORE_TYPES
        ]
        lines.append(
            f"| {ARM_LABELS[arm]} | {total} | {complete} | {verified} | {failures} | {pending} | "
            f"{candidates}/{total * BUDGET} | {scores[0][0]} | {rate(scores[0][1], total)} | "
            f"{scores[1][0]} | {rate(scores[1][1], total)} |"
        )

    if features:
        labels = ", ".join(
            f"{row['input_id']} {row['query_feature_rows']} → {row['msa_feature_rows']}"
            for row in features
        )
        lines.extend([
            "",
            f"Native AF3 pilot feature depths changed from query-only to MSA as follows. {labels}. "
            "[AF3 feature validation](msa_feature_validation.json)",
        ])
    receptor_groups = {
        item["id"]: tuple(sorted(tuple(chain) for chain in item["chains"])) for item in inputs
    }
    lines.extend([
        "",
        "## Paired comparisons",
        "",
        "Success uses ligand RMSD < 2.0 Å. All comparisons use inputs scored in both arms. "
        "Deltas subtract the left arm from the right arm. The main Top-1 success delta interval "
        "uses a paired bootstrap clustered by exact RNA receptor sequence.",
        "",
        "| Comparison | Subset | Metric | Paired | Left success | Right success | "
        "Success Δ (pp) | 95% interval (pp) | Left median (Å) | Right median (Å) | Median Δ (Å) |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ])
    for name, subset, left_arm, right_arm in COMPARISONS:
        for metric in SCORE_TYPES:
            delta = f"{metric}_delta_ligand_rmsd"
            paired = [
                row for row in comparisons
                if row["comparison"] == name and row["subset"] == subset and delta in row
            ]
            n = len(paired)
            if not n:
                lines.append(f"| {name} | {subset} | {metric} | 0 | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
                continue
            successes = [sum(row[f"{metric}_{side}_success"] for row in paired) for side in ("left", "right")]
            center = [median(row[f"{metric}_{side}_ligand_rmsd"] for row in paired) for side in ("left", "right")]
            interval = clustered_success_interval(paired, metric, receptor_groups) if (
                metric == "top1" and subset != "pilot"
            ) else None
            interval_text = f"[{interval[0]:+.1f}, {interval[1]:+.1f}]" if interval else "N/A"
            lines.append(
                f"| {name} | {subset} | {metric} | {n} | {rate(successes[0], n)} | "
                f"{rate(successes[1], n)} | {100 * (successes[1] - successes[0]) / n:+.1f} | "
                f"{interval_text} | {center[0]:.3f} | {center[1]:.3f} | "
                f"{median(row[delta] for row in paired):+.3f} |"
            )

    score_rows = {(row["arm"], row["input_id"]): row for row in rows}
    lines.extend([
        "",
        "## Pilot pose diversity",
        "",
        "Diversity is computed from unordered pairs of predicted candidates for the same input and "
        "arm. Each pair is aligned by RNA C1′, then compared by symmetry-corrected ligand RMSD. "
        "The table uses complete verified pools. Available pairs from incomplete pools are retained "
        "in the diversity CSVs.",
        "",
        "| Input | Arm | Pairs | Ligand RMSD median [Q1, Q3] (Å) | Top-1 to experiment (Å) | "
        "Best-of-20 to experiment (Å) |",
        "| --- | --- | ---: | --- | ---: | ---: |",
    ])
    for row in diversity:
        if not row["pool_verified"]:
            continue
        ligand = "N/A"
        if row["n_scored_pairs"]:
            q25, q50, q75 = (row[f"ligand_rmsd_{key}"] for key in ("q25", "median", "q75"))
            ligand = f"{q50:.3f} [{q25:.3f}, {q75:.3f}]"
        result = score_rows[row["arm"], row["input_id"]]
        rmsds = [
            f"{result[f'{metric}_ligand_rmsd']:.3f}" if result.get(f"{metric}_ligand_rmsd") is not None
            else "N/A" for metric in SCORE_TYPES
        ]
        lines.append(
            f"| {row['input_id']} | {ARM_LABELS[row['arm']]} | "
            f"{row['n_scored_pairs']}/{row['n_expected_pairs']} | "
            f"{ligand} | {rmsds[0]} | {rmsds[1]} |"
        )

    diagnostics = [
        row for row in rows if row["model_state"] in terminal or
        (row["model_state"] == "complete" and not row["pool_verified"])
    ]
    if diagnostics:
        lines.extend(["", "## Incomplete model pools", ""])
        for row in diagnostics:
            reason = row["pool_reason"].splitlines()[0]
            lines.append(f"- {row['arm']} {row['input_id']} ({row['model_state']}). {reason}")
    lines.extend([
        "",
        "## Scoring and files",
        "",
        "Each arm uses a globally confidence-ranked pool of 20 structures. Best-of-20 is the "
        "minimum ligand RMSD against the experimental reference among all 20 candidates. The "
        "input-level scores use the smaller RMSD when alternate experimental references map "
        "to the same chemical input. Completed candidate files are checked against recorded "
        "hashes before scoring.",
        "",
        "- [Reference scores](reference_scores.csv)",
        "- [Sample scores and diagnostics](sample_scores.csv)",
        "- [Input scores and run status](input_comparison.csv)",
        "- [Paired input effects](paired_differences.csv)",
        "- [Pilot diversity summaries](pose_diversity.csv)",
        "- [Individual pilot prediction pairs](pose_diversity_pairs.csv)",
        "- [MSA coverage per input](msa_coverage.csv)",
        "- [Experimental self-checks](self_checks.csv)",
        "- [Original benchmark](../rl_benchmark/summary.md)",
        "",
    ])
    return "\n".join(lines)


def provenance_error(root, job, active, queries=None):
    if active.get("state") != "ready":
        return "Active prepared input is not ready"
    expected = active.get("input_file")
    if not expected or job.get("input_file") != expected:
        return "Signed input does not match the active prepared path"
    source = root / expected
    try:
        if hash_file(source) != job.get("signature", {}).get("input_sha256"):
            return "Active input hash does not match the signed inference source"
        if queries is not None:
            alignments = {
                item["rna"]["id"]: item["rna"]["unpairedMsa"]
                for item in read_json(source)["sequences"] if "rna" in item
            }
            if set(alignments) != {row["id"] for row in active["chains"]}:
                return "Active MSA chain IDs do not match the signed input"
            for chain in active["chains"]:
                text = alignments[chain["id"]]
                record = queries[chain["query_sha256"]]
                if sha256(text.encode()).hexdigest() != record["a3m_sha256"]:
                    return f"Active RNA chain {chain['id']} A3M hash differs from the MSA manifest"
                depth, homologs = verify_a3m(record["sequence"], text)
                if (depth, homologs) != (chain["depth"], chain["homolog_count"]):
                    return f"Active RNA chain {chain['id']} MSA depth differs from the manifest"
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return f"Could not validate active input provenance: {exc}"
    return ""


def run(root):
    data = root / "data" / "rl_benchmark"
    results = root / "results" / "rl_benchmark_msa"
    results.mkdir(parents=True, exist_ok=True)
    prepared = read_json(data / "prepared.json")
    baseline_inputs = read_json(data / "model_inputs.json")["inputs"]
    manifest_file = root / "data" / "rl_benchmark_msa" / "msa_manifest.json"
    msa_bundle = read_json(manifest_file) if manifest_file.exists() else {}
    manifest = msa_bundle.get("inputs", {})
    inputs, exclusions = [], []
    for item in prepared["inputs"]:
        states = baseline_inputs.get(item["id"], {})
        exact = all(states.get(model, {}).get("state") == "ready" for model in ("af3", "boltz2"))
        (inputs if exact else exclusions).append(item)

    ligands = {ccd: load_ligand(data, ccd) for ccd in {item["ligand_ccd"] for item in inputs}}
    checks = {}
    for item in inputs:
        ligand, error = ligands[item["ligand_ccd"]]
        for pose in item["poses"]:
            checks[pose] = check_reference(
                pose, prepared["references"].get(pose), ligand, error or
                prepared.get("pose_failures", {}).get(pose, "No prepared reference coordinates")
            )

    coverages = {item["id"]: msa_metadata(manifest.get(item["id"], {})) for item in inputs}
    reference_rows, sample_rows, input_rows = [], [], []
    diversity, diversity_pairs = [], []
    for arm in ARMS:
        model = ARMS[arm].model
        for item in inputs:
            ident, ccd = item["id"], item["ligand_ccd"]
            if arm not in MAIN_ARMS and ident not in PILOT_IDS:
                continue
            coverage = coverages[ident]
            job = load_job(results / arm / ident)
            if job["state"] == "not_started" and ARMS[arm].external_msa and coverage["msa_state"] == "failed":
                job.update(state="missing_input", reason=coverage["msa_reason"] or "MSA preparation failed")
            if job["samples"]:
                treatment = ARMS[arm].external_msa
                error = provenance_error(
                    root, job, manifest.get(ident, {}) if treatment else baseline_inputs[ident][model],
                    queries=msa_bundle.get("queries", {}) if treatment else None,
                )
                if error:
                    job.update(state="stale_input", reason=error, samples=[])
            ligand, error = ligands[ccd]
            parsed = list(score_samples(root, job, item, model, ligand, error, sample_count=BUDGET))
            pool_reason = pool_problem(arm, ident, job, parsed)
            base = {
                "arm": arm, "model": model, "input_id": ident, "ligand_ccd": ccd,
                "model_state": job["state"], "model_reason": job.get("reason", ""),
                "pool_verified": not pool_reason, "pool_reason": pool_reason, **coverage,
            }
            arm_references = []
            for pose in item["poses"]:
                row, samples = reference_results(
                    {**base, "pose_id": pose}, prepared["references"].get(pose), checks[pose],
                    parsed, ligand, sample_count=BUDGET,
                )
                if pool_reason:
                    for metric in SCORE_TYPES:
                        for field in SCORE_FIELDS:
                            row.pop(f"{metric}_{field}", None)
                    row.update(
                        top1_score_status="unscorable" if parsed else row["top1_score_status"],
                        top1_score_reason=pool_reason,
                    )
                arm_references.append(row)
                sample_rows.extend(samples)
            reference_rows.extend(arm_references)
            input_rows.append(aggregate_input(base, item, arm_references, len(job["samples"])))
            if ident in PILOT_IDS:
                row, pairs = diversity_results(base, parsed, ligand)
                diversity.append(row)
                diversity_pairs.extend(pairs)

    comparisons = list(paired_differences(input_rows))
    write_csv(results / "reference_scores.csv", reference_rows, (
        *BASE_FIELDS, "pose_id", "top1_score_status", "top1_score_reason",
        *(f"top1_{field}" for field in SCORE_FIELDS), "best_of_20_scored_samples",
        *(f"best_of_20_{field}" for field in SCORE_FIELDS),
        *(f"best_available_{field}" for field in SCORE_FIELDS),
    ))
    write_csv(results / "sample_scores.csv", sample_rows, (
        *BASE_FIELDS, "pose_id", "score_status", "score_reason", *SCORE_FIELDS,
    ))
    write_csv(results / "input_comparison.csv", input_rows, (
        *BASE_FIELDS, "sample_budget", "n_samples_reported", "n_references", "pose_ids",
        *(key for metric in SCORE_TYPES for key in (
            f"n_references_scored_{metric}", f"{metric}_pose_id",
            *(f"{metric}_{field}" for field in SCORE_FIELDS),
        )),
    ))
    write_csv(results / "paired_differences.csv", comparisons, (
        "comparison", "subset", "input_id", "left_arm", "right_arm", "left_state", "right_state",
        *MSA_FIELDS,
        *(key for metric in SCORE_TYPES for key in (
            *(f"{metric}_{side}_{field}" for side in ("left", "right")
              for field in ("ligand_rmsd", "success", "pose_id")),
            f"{metric}_delta_ligand_rmsd",
        )),
    ))
    write_csv(results / "pose_diversity.csv", diversity, (
        *BASE_FIELDS, "sample_budget", "n_available_samples", "n_expected_pairs", "n_scored_pairs",
        *(f"{metric}_{q}" for metric in ("ligand_rmsd", "rna_c1_rmsd") for q in ("q25", "median", "q75")),
    ))
    write_csv(results / "pose_diversity_pairs.csv", diversity_pairs, (
        *BASE_FIELDS, *(f"{f}_{s}" for s in ("a", "b") for f in ("rank", "sample_id", "seed")),
        "score_status", "score_reason", *PAIR_METRICS,
    ))
    write_csv(results / "msa_coverage.csv", (
        {"input_id": ident, **row} for ident, row in coverages.items()
    ), ("input_id", *MSA_FIELDS))
    write_csv(results / "self_checks.csv", checks.values(), (
        "pose_id", "state", "reason", "symmetry_validated", "symmetry_reason", *METRICS,
    ))
    feature_path = results / "msa_feature_validation.json"
    features = read_json(feature_path) if feature_path.exists() else []
    write_markdown(
        results / "summary.md",
        render_summary(inputs, exclusions, list(coverages.values()), input_rows, comparisons, diversity,
                       list(checks.values()), features),
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    arguments = parser.parse_args()
    output = run(arguments.root.resolve())
    print(f"MSA and sampling score tables saved in {output}")


if __name__ == "__main__":
    main()
