"""Reconstruct report tables 3–9 from pre-scored candidate–reference comparisons."""

import argparse
import csv
import math
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean, median

import intervals
from intervals import CONDITIONS, CUTOFF, METRICS

ROOT = Path(__file__).resolve().parents[1]
GLOBAL = ("rna_rmsd", "pocket_rmsd", "ligand_rmsd")


def hit(row, *metrics):
    return all(float(row[m]) < CUTOFF for m in metrics)


def choose_reference(rows):
    """One reference per candidate. Never take separate column-wise minima."""
    return min(rows, key=lambda r: (float(r["ligand_rmsd"]), r["reference_id"]))


def read_pools(data):
    with (data / "reference-pockets-10a.csv").open(encoding="utf-8", newline="") as f:
        refs = {r["reference_id"]: r for r in csv.DictReader(f)}
    if len(refs) != 74 or any(float(r["pocket_radius"]) != 10 or float(r["contact_cutoff"]) != 4
                              for r in refs.values()):
        raise ValueError("Expected 74 reference pockets at 10 Å and contacts at 4 Å")

    groups = defaultdict(list)
    targets = defaultdict(set)
    with (data / "candidate-scores-10a.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            label, target, ref = r["condition"], r["complex_id"], r["reference_id"]
            rank = int(r["rank"])
            if label not in CONDITIONS or rank not in range(1, 51) or ref not in refs:
                raise ValueError("Unexpected condition, rank or reference ID")
            if any(refs[ref][k] != r[k] for k in ("pocket_residues", "ligand_ccd", "reference_min_distance")):
                raise ValueError(f"Reference mismatch for {ref}")
            for key in (*METRICS, "min_distance", "centroid_distance", "ligand_plddt"):
                x = float(r[key])
                if not math.isfinite(x) or x < 0:
                    raise ValueError(f"Invalid {key} at {ref}")
            for key in ("residues", "features"):
                if not 0 <= int(r["recovered_" + key]) <= int(r["reference_" + key]):
                    raise ValueError(f"Invalid contact counts at {ref}")
            targets[target].add(ref)
            groups[label, target, rank].append(r)
    if (len(targets), len(groups), sum(map(len, groups.values()))) != (67, 10050, 11100):
        raise ValueError("Expected 67 complexes, 10,050 candidates and 11,100 comparisons")
    if set.union(*targets.values()) != set(refs) or Counter(map(len, targets.values())) != {1: 60, 2: 7}:
        raise ValueError("Expected seven complexes with two references each")

    pools = {condition: {} for condition in CONDITIONS}
    for label in CONDITIONS:
        for target in sorted(targets):
            ranked = []
            for rank in range(1, 51):
                rows = groups[label, target, rank]
                if (Counter(r["reference_id"] for r in rows) != Counter(targets[target])
                        or len({(r["seed"], r["sample_index"], r["confidence"]) for r in rows}) != 1):
                    raise ValueError(f"Missing or duplicate comparison for {label} {target} {rank}")
                ranked.append(choose_reference(rows))
            ids = {(int(r["seed"]), int(r["sample_index"])) for r in ranked}
            if ids != {(s, i) for s in range(42, 52) for i in range(5)}:
                raise ValueError(f"Incomplete sampling for {label} {target}")
            if any(float(a["confidence"]) < float(b["confidence"]) for a, b in zip(ranked, ranked[1:])):
                raise ValueError(f"Non-monotone model ranking for {label} {target}")
            pools[label][target] = ranked
    return pools


def summary(label, targets):
    top = [rows[0] for rows in targets.values()]
    successes = sum(hit(r, "ligand_rmsd") for r in top)
    any_hit = sum(any(hit(r, "ligand_rmsd") for r in rows) for rows in targets.values())
    return dict(
        condition=label, complexes=len(top),
        rna_median=median(float(r["rna_rmsd"]) for r in top),
        ligand_median=median(float(r["ligand_rmsd"]) for r in top),
        rna_top1=sum(hit(r, "rna_rmsd") for r in top),
        pocket_top1=sum(hit(r, "pocket_rmsd") for r in top),
        ligand_top1=successes, joint_top1=sum(hit(r, *GLOBAL) for r in top),
        joint_any50=sum(any(hit(r, *GLOBAL) for r in pool) for pool in targets.values()),
        ligand_any50=any_hit, generation_failures=len(top) - any_hit,
        selection_failures=any_hit - successes,
        generation_share_pct=100 * (len(top) - any_hit) / (len(top) - successes) if len(top) > successes else "",
        conditional_top1_pct=100 * successes / any_hit if any_hit else "",
    )


def pocket_diagnostics(label, targets):
    top = [pool[0] for pool in targets.values()]
    good = [r for r in top if hit(r, "pocket_local_rmsd")]
    bad = [r for r in top if not hit(r, "pocket_local_rmsd")]
    failed = [r for r in good if not hit(r, "ligand_local_rmsd")]
    matched = [pool for pool in targets.values()
               if any(hit(r, "rna_rmsd", "pocket_local_rmsd") for r in pool)]
    return dict(
        condition=label, local_pocket_success=len(good),
        ligand_global_in_good_pocket=sum(hit(r, "ligand_rmsd") for r in good),
        local_pocket_failure=len(bad),
        ligand_global_in_bad_pocket=sum(hit(r, "ligand_rmsd") for r in bad),
        local_pose_failed_far=sum(float(r["centroid_distance"]) > CUTOFF for r in failed),
        local_pose_failed_near=sum(float(r["centroid_distance"]) <= CUTOFF for r in failed),
        local_joint_success=len(good) - len(failed),
        ligand_local_top1=sum(hit(r, "ligand_local_rmsd") for r in top),
        rna_and_local_pocket_any50=len(matched),
        no_ligand_hit_in_matched=sum(not any(hit(r, "ligand_rmsd") for r in pool) for pool in matched),
    )


def contacts(label, targets):
    top = [pool[0] for pool in targets.values()]
    for success in (False, True):
        rows = [r for r in top if hit(r, "ligand_rmsd") == success]
        yield dict(
            condition=label, ligand_global_success=int(success), complexes=len(rows),
            median_feature_recall_pct=100 * median(int(r["recovered_features"]) / int(r["reference_features"])
                                                   for r in rows) if rows else "",
            all_residues_recovered=sum(r["reference_residues"] == r["recovered_residues"] for r in rows),
            min_distance_below_2a=sum(float(r["min_distance"]) < CUTOFF for r in rows),
        )


def sampling_curve(pools):
    """Enumerate seed subsets. Keep the original model ordering within each one."""
    for condition, targets in pools.items():
        ranked = [[(int(r["seed"]), hit(r, "ligand_rmsd")) for r in rows] for rows in targets.values()]
        for size in range(1, 11):
            top, any_hit = [], []
            for groups in combinations(range(42, 52), size):
                keep = set(groups)
                subset = [[ok for seed, ok in rows if seed in keep] for rows in ranked]
                top.append(sum(rows[0] for rows in subset))
                any_hit.append(sum(any(rows) for rows in subset))
            yield dict(condition=condition, candidates=size * 5, subsets=len(top),
                       mean_top1=mean(top), mean_any=mean(any_hit))


def save(path, rows):
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    pools = read_pools(args.data)
    ranking, msa = intervals.compute(pools)
    for stats in ranking:
        top = [p[0] for p in pools[stats["condition"]].values() if float(p[0]["ligand_plddt"]) >= 80]
        stats["high_plddt"] = len(top)
        stats["high_plddt_failed"] = sum(not hit(r, "ligand_rmsd") for r in top)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    save(out / "summary.csv", (summary(c, targets) for c, targets in pools.items()))
    save(out / "ranking.csv", ranking)
    save(out / "pocket-10a.csv", (pocket_diagnostics(c, targets) for c, targets in pools.items()))
    save(out / "contacts.csv", (r for c, targets in pools.items() for r in contacts(c, targets)))
    save(out / "msa-effect.csv", msa)
    save(out / "sampling-curve.csv", sampling_curve(pools))
    save(out / "top1-10a.csv", (rows[0] for targets in pools.values() for rows in targets.values()))
    print(f"Verified 10,050 candidates and wrote seven result tables to {out}")


if __name__ == "__main__":
    main()

