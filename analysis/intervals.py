"""Receptor-block percentile intervals for the ranking and paired MSA comparisons.

The ranking interval is a fresh estimate using the sampling analysis seed.
The paired MSA interval follows the original first-occurrence block order.
Both estimates resample receptors and retain every complex in each drawn block.
"""

from collections import defaultdict

import numpy as np


CONDITIONS = ("af3_single", "af3_msa", "boltz2_single")
METRICS = (
    "rna_rmsd",
    "pocket_rmsd",
    "pocket_local_rmsd",
    "ligand_rmsd",
    "ligand_local_rmsd",
)
RANKING_SEED = 20261212
MSA_SEED = 7301
CUTOFF = 2.0


def _ranking_intervals(pools, ids, receptors):
    # The public receptor IDs retain the sorted original receptor-group order.
    labels, index = np.unique(receptors, return_inverse=True)
    sizes = np.bincount(index)
    rng = np.random.default_rng(RANKING_SEED)
    draws = rng.integers(len(labels), size=(30_000, len(labels)))
    denominators = sizes[draws].sum(axis=1)

    rows = []
    for condition in CONDITIONS:
        scores = np.array([
            [float(r["ligand_rmsd"]) for r in pools[condition][key]] for key in ids
        ])
        if scores.shape != (len(ids), 50) or not np.isfinite(scores).all():
            raise ValueError("Expected 50 finite ligand RMSDs per complex")
        success = scores < CUTOFF
        random_rate = success.mean(axis=1)
        delta = success[:, 0] - random_rate
        totals = np.bincount(index, weights=delta)
        differences = totals[draws].sum(axis=1) / denominators * 100
        low, high = np.quantile(differences, [0.025, 0.975])
        rows.append({
            "condition": condition,
            "complexes": len(ids),
            "receptors": len(labels),
            "top1_successes": int(success[:, 0].sum()),
            "random_expected": float(success.sum()) / 50,
            "difference_pp": float(delta.mean() * 100),
            "ci_low_pp": float(low),
            "ci_high_pp": float(high),
        })
    return rows


def _paired_intervals(pools, ids):
    # Group in first-occurrence order after sorting complex IDs and filtering.
    by_receptor = defaultdict(list)
    single_hits = np.zeros(len(METRICS), dtype=int)
    msa_hits = np.zeros(len(METRICS), dtype=int)
    for key in ids:
        single = pools["af3_single"][key][0]
        if single["has_homologs"] == "1":
            msa = pools["af3_msa"][key][0]
            single_hits += [float(single[m]) < CUTOFF for m in METRICS]
            msa_hits += [float(msa[m]) < CUTOFF for m in METRICS]
            by_receptor[single["receptor_id"]].append([
                float(msa[name]) - float(single[name]) for name in METRICS
            ])
    if not by_receptor:
        raise ValueError("No paired AF3 inputs with homologs")
    groups = [np.asarray(block) for block in by_receptor.values()]
    paired = np.concatenate(groups)
    if not np.isfinite(paired).all():
        raise ValueError("Paired RMSDs must be finite")
    rng = np.random.default_rng(MSA_SEED)
    draws = rng.integers(len(groups), size=(5_000, len(groups)))
    # Using the same draws for all five columns preserves their pairing.
    estimates = [
        np.median(np.concatenate([groups[i] for i in draw]), axis=0)
        for draw in draws
    ]
    low, high = np.quantile(estimates, [0.025, 0.975], axis=0)
    medians = np.median(paired, axis=0)
    return [{
        "metric": name,
        "pairs": len(paired),
        "receptors": len(groups),
        "improved": int(np.count_nonzero(paired[:, i] < -1e-8)),
        "single_top1_success": int(single_hits[i]),
        "msa_top1_success": int(msa_hits[i]),
        "median_delta": float(medians[i]),
        "ci_low": float(low[i]),
        "ci_high": float(high[i]),
    } for i, name in enumerate(METRICS)]


def compute(pools):
    """Return ranking differences in percentage points and paired MSA deltas in Å.

    Each input list must be in native rank order with one reference per candidate.
    Paired deltas are MSA minus single-sequence RMSD. Differences up to 1e-8 Å
    in magnitude count as ties, following the source MSA analysis.
    """
    ids = sorted(pools["af3_single"])
    if not ids or any(sorted(pools[c]) != ids for c in CONDITIONS):
        raise ValueError("Conditions must share the same nonempty set of complexes")
    receptors = []
    for key in ids:
        labels = {
            (r["receptor_id"], r["has_homologs"])
            for c in CONDITIONS for r in pools[c][key]
        }
        if len(labels) != 1 or any(len(pools[c][key]) != 50 for c in CONDITIONS):
            raise ValueError(f"Inconsistent group labels or candidate count for {key}")
        receptor, flag = labels.pop()
        if not receptor or flag not in {"0", "1"}:
            raise ValueError(f"Invalid receptor or homolog indicator for {key}")
        receptors.append(receptor)
    return _ranking_intervals(pools, ids, receptors), _paired_intervals(pools, ids)
