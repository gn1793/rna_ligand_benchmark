"""Score native-ranked RNA–ligand predictions against prepared holo references."""

import argparse
import csv
from collections import Counter, defaultdict
from itertools import permutations, product
import json
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile

import gemmi
import numpy as np

from rl_infer import hash_file


MODELS = ("af3", "boltz2")
C1 = "C1'"
CONTACT_DISTANCE = 4.0
SUCCESS_RMSD = 2.0
SAMPLE_COUNT = 5
SELF_TOLERANCE = 1e-6
METRICS = (
    "ligand_rmsd", "success", "rna_c1_rmsd", "n_c1_pairs",
    "n_ligand_heavy_atoms", "n_reference_ligand_heavy_atoms",
    "contact_recall", "n_reference_contact_residues", "n_recovered_contact_residues",
    "rna_chain_assignment",
)
MANIFEST_FIELDS = ("pose_id", "assembly_id", "rna_copies", "ligand_ccd")
MODEL_SUMMARY_FIELDS = (
    "state", "reason", "n_samples_reported", "n_references_scored_top1",
    "top1_pose_id", "top1_sample_id", "top1_ligand_rmsd", "top1_success",
    "top1_rna_c1_rmsd", "top1_contact_recall",
    "n_references_scored_best_of_5", "best_of_5_pose_id", "best_of_5_sample_id",
    "best_of_5_ligand_rmsd", "best_of_5_success",
)


def read_json(path):
    with path.open() as stream:
        return json.load(stream)


def cif_rows(block, prefix, tags):
    return (
        [gemmi.cif.as_string(value) for value in row]
        for row in block.find(prefix, tags)
    )


def read_prediction(path, benchmark_input, ligand, model):
    block = gemmi.cif.read_file(str(path)).sole_block()
    asym_entities = dict(cif_rows(block, "_struct_asym.", ["id", "entity_id"]))
    entity_monomers = defaultdict(dict)
    for entity, number, monomer in cif_rows(
        block, "_entity_poly_seq.", ["entity_id", "num", "mon_id"]
    ):
        position = int(number)
        if position in entity_monomers[entity] and entity_monomers[entity][position] != monomer:
            raise ValueError(f"Prediction entity {entity} has multiple CCDs at {position}")
        entity_monomers[entity][position] = monomer

    atoms = defaultdict(lambda: defaultdict(dict))
    monomers = defaultdict(dict)
    small_molecules = defaultdict(dict)
    atom_name_map = ligand[f"{model}_atom_names"]
    tags = [
        "label_asym_id", "label_seq_id", "label_comp_id", "label_atom_id",
        "type_symbol", "Cartn_x", "Cartn_y", "Cartn_z", "pdbx_PDB_model_num",
    ]
    for chain, position, component, atom, element, x, y, z, model_number in cif_rows(
        block, "_atom_site.", tags
    ):
        if model_number != "1" or element.upper() in {"H", "D", "T"}:
            continue
        coordinate = [float(x), float(y), float(z)]
        if not np.isfinite(coordinate).all():
            raise ValueError(f"Prediction has a non-finite coordinate for {chain}/{position}/{atom}")
        if position:
            previous = monomers[chain].setdefault(int(position), component)
            if previous != component:
                raise ValueError(f"Multiple residue CCDs at {chain}/{position}")
            target = atoms[chain][position]
        else:
            if atom not in atom_name_map:
                raise ValueError(f"Unmapped predicted ligand heavy atom {chain}/{atom}")
            atom = atom_name_map[atom]
            target = small_molecules[chain]
        if atom in target:
            raise ValueError(f"Duplicate predicted atom {chain}/{position}/{atom}")
        target[atom] = coordinate

    sequences = Counter(tuple(sequence) for sequence in benchmark_input["chains"])
    predicted_chains = []
    for chain, observed in sorted(monomers.items()):
        full = entity_monomers.get(asym_entities.get(chain))
        possible = [
            sequence for sequence in sequences
            if (not full or full == dict(enumerate(sequence, 1)))
            and all(1 <= pos <= len(sequence) and sequence[pos - 1] == ccd
                    for pos, ccd in observed.items())
        ]
        if len(possible) != 1:
            raise ValueError(
                f"Predicted RNA chain {chain} has {len(possible)} exact input-sequence matches"
            )
        predicted_chains.append({
            "asym_id": chain, "sequence": possible[0], "residues": dict(atoms[chain]),
        })
    if Counter(chain["sequence"] for chain in predicted_chains) != sequences:
        raise ValueError("Prediction RNA chains do not match the input CCD sequences and copy counts")
    if len(small_molecules) != 1:
        raise ValueError(f"Expected one predicted ligand chain, found {len(small_molecules)}")
    ligand_atoms = next(iter(small_molecules.values()))
    missing = set(ligand["atom_names"]) - ligand_atoms.keys()
    unexpected = ligand_atoms.keys() - set(ligand["atom_names"])
    if missing or unexpected:
        raise ValueError(
            f"Ligand heavy atom mismatch, missing {sorted(missing)}, unexpected {sorted(unexpected)}"
        )
    return {"chains": predicted_chains, "ligand": ligand_atoms}


def rigid_fit(moving, fixed):
    moving = np.asarray(moving, dtype=float)
    fixed = np.asarray(fixed, dtype=float)
    center_moving = moving.mean(axis=0)
    center_fixed = fixed.mean(axis=0)
    left, singular, right = np.linalg.svd((moving - center_moving).T @ (fixed - center_fixed))
    if singular[1] <= 1e-12 * singular[0]:
        raise ValueError("Common RNA C1′ atoms do not define a non-collinear fit")
    correction = np.eye(3)
    correction[2, 2] = -1 if np.linalg.det(left @ right) < 0 else 1
    rotation = left @ correction @ right
    translation = center_fixed - center_moving @ rotation
    residual = moving @ rotation + translation - fixed
    rmsd = float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1))))
    return rmsd, rotation, translation


def fit_rna(predicted, reference):
    predicted_groups = defaultdict(list)
    reference_groups = defaultdict(list)
    for index, chain in enumerate(predicted):
        predicted_groups[tuple(chain["sequence"])].append(index)
    for index, chain in enumerate(reference):
        reference_groups[tuple(chain["sequence"])].append(index)
    if {seq: len(ids) for seq, ids in predicted_groups.items()} != {
        seq: len(ids) for seq, ids in reference_groups.items()
    }:
        raise ValueError("RNA chain CCD sequences or copy counts differ from the reference")

    reference_ids = [i for group in reference_groups.values() for i in group]
    choices = [permutations(predicted_groups[sequence]) for sequence in reference_groups]
    best = None
    for choices_per_group in product(*choices):
        predicted_ids = [i for group in choices_per_group for i in group]
        corresponding = dict(zip(reference_ids, predicted_ids))
        assignment = tuple(corresponding[i] for i in range(len(reference)))
        moving, fixed = [], []
        for chain, predicted_index in zip(reference, assignment):
            pred_residues = predicted[predicted_index]["residues"]
            for position, ref_atoms in chain["residues"].items():
                pred_atoms = pred_residues.get(position, {})
                if C1 in ref_atoms and C1 in pred_atoms:
                    moving.append(pred_atoms[C1])
                    fixed.append(ref_atoms[C1])
        if len(fixed) < 3:
            continue
        try:
            rmsd, rotation, translation = rigid_fit(moving, fixed)
        except ValueError:
            continue
        key = round(rmsd, 12), -len(fixed), assignment
        if best is None or key < best[0]:
            best = (key, rmsd, rotation, translation, assignment, len(fixed))
    if best is None:
        raise ValueError("No RNA chain correspondence has three non-collinear common C1′ atoms")
    return best[1:]


def contact_positions(residues, ligand_xyz):
    contacts = set()
    for position, atoms in residues.items():
        if atoms:
            deltas = np.asarray(list(atoms.values()))[:, None, :] - ligand_xyz[None, :, :]
            if np.any(np.sum(deltas ** 2, axis=-1) <= CONTACT_DISTANCE ** 2):
                contacts.add(position)
    return contacts


def ligand_rmsd_after_fit(pred_atoms, ref_atoms, ligand, rotation, translation, self_match=False):
    """Apply a receptor alignment and minimize ligand RMSD over CCD atom mappings."""
    expected_atoms = ligand["atom_names"]
    if (not ref_atoms or not ref_atoms.keys() <= set(expected_atoms)
            or not np.isfinite(list(ref_atoms.values())).all()):
        extra = sorted(ref_atoms.keys() - set(expected_atoms))
        raise ValueError(f"Experimental ligand coordinates do not match CCD heavy atoms, extra {extra}")
    if not self_match and set(pred_atoms) != set(expected_atoms):
        raise ValueError("Prediction does not contain every mapped CCD ligand heavy atom")

    observed_indices = [index for index, atom in enumerate(expected_atoms) if atom in ref_atoms]
    reference_ligand = np.asarray([ref_atoms[expected_atoms[i]] for i in observed_indices])
    ligand_rmsd = np.inf
    for permutation in ligand["automorphisms"]:
        corresponding_atoms = [expected_atoms[permutation[i]] for i in observed_indices]
        if not all(atom in pred_atoms for atom in corresponding_atoms):
            continue
        mapped = np.asarray([pred_atoms[atom] for atom in corresponding_atoms])
        residual = mapped @ rotation + translation - reference_ligand
        ligand_rmsd = min(ligand_rmsd, float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))))
    if not np.isfinite(ligand_rmsd):
        raise ValueError("No CCD automorphism can map all observed experimental ligand atoms")
    return ligand_rmsd, reference_ligand


def score_structure(prediction, reference, ligand, self_match=False):
    predicted_chains = prediction["chains"]
    reference_chains = reference["chains"]
    rna_rmsd, rotation, translation, assignment, n_pairs = fit_rna(
        predicted_chains, reference_chains
    )
    ref_atoms, pred_atoms = reference["ligand"], prediction["ligand"]
    ligand_rmsd, reference_ligand = ligand_rmsd_after_fit(
        pred_atoms, ref_atoms, ligand, rotation, translation, self_match
    )

    predicted_ligand = np.asarray(list(pred_atoms.values()))
    n_native, n_recovered = 0, 0
    chain_names = []
    for ref_chain, pred_index in zip(reference_chains, assignment):
        pred_chain = predicted_chains[pred_index]
        native_contacts = contact_positions(ref_chain["residues"], reference_ligand)
        predicted_contacts = contact_positions(pred_chain["residues"], predicted_ligand)
        n_native += len(native_contacts)
        n_recovered += len(native_contacts & predicted_contacts)
        chain_names.append(
            f"{ref_chain['asym_id']}@{ref_chain['operator_id']}={pred_chain['asym_id']}"
        )
    return {
        "ligand_rmsd": ligand_rmsd,
        "success": ligand_rmsd < SUCCESS_RMSD,
        "rna_c1_rmsd": rna_rmsd,
        "n_c1_pairs": n_pairs,
        "n_ligand_heavy_atoms": len(ligand["atom_names"]),
        "n_reference_ligand_heavy_atoms": len(ref_atoms),
        "contact_recall": n_recovered / n_native if n_native else None,
        "n_reference_contact_residues": n_native,
        "n_recovered_contact_residues": n_recovered,
        "rna_chain_assignment": "|".join(chain_names),
    }


def write_csv(path, rows, fieldnames):
    with NamedTemporaryFile(dir=path.parent, mode="w", newline="", delete=False) as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    Path(stream.name).replace(path)


def write_markdown(path, text):
    with NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        stream.write(text)
    Path(stream.name).replace(path)


def load_ligand(data, ccd):
    try:
        ligand = read_json(data / "ligands" / f"{ccd}.json")
        if ligand.get("error"):
            raise ValueError(ligand["error"])
        names = ligand["atom_names"]
        indices = list(range(len(names)))
        if (not names or len(names) != len(set(names))
                or not ligand["automorphisms"] or indices not in ligand["automorphisms"]
                or any(sorted(mapping) != indices for mapping in ligand["automorphisms"])):
            raise ValueError("Malformed CCD atom names or automorphisms")
        return ligand, ""
    except (OSError, ValueError, KeyError, TypeError) as error:
        return None, str(error)


def load_job(directory, preparation=None):
    path = directory / "status.json"
    preparation = preparation or {}
    if not path.exists():
        if preparation.get("state") == "unsupported":
            return {"state": "unsupported", "reason": preparation["reason"], "samples": []}
        return {"state": "not_started", "reason": "No run status", "samples": []}
    try:
        status = read_json(path)
        if (status["state"] == "unsupported" and status.get("origin") == "input_preparation"
                and preparation.get("state") == "ready"):
            status["state"] = "pending"
            status["reason"] = (
                "A validated input supersedes the earlier unsupported state. " + status.get("reason", "")
            )
        ranks = [int(sample["rank"]) for sample in status.get("samples", [])]
        if any(rank < 1 for rank in ranks) or len(ranks) != len(set(ranks)):
            raise ValueError("Native sample ranks must be unique positive integers")
        status["samples"] = sorted(status.get("samples", []), key=lambda s: int(s["rank"]))
        return status
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"state": "invalid_status", "reason": str(error), "samples": []}


def score_samples(root, job, item, model, ligand, ligand_error, sample_count=SAMPLE_COUNT):
    for sample in job["samples"]:
        if int(sample["rank"]) > sample_count:
            continue
        row = {
            "rank": int(sample["rank"]), "sample_id": sample.get("sample_id"),
            "cif": sample.get("cif"), "confidence": sample.get("confidence"),
            "seed": sample.get("seed"), "native_rank": sample.get("native_rank"),
        }
        try:
            if ligand is None:
                raise ValueError(ligand_error)
            coordinate_path = root / sample["cif"]
            if hash_file(coordinate_path) != sample.get("cif_sha256"):
                raise ValueError(f"CIF SHA-256 mismatch for {coordinate_path}")
            for artifact, digest in (
                ("confidence_json", "confidence_sha256"),
                ("full_confidence_json", "full_confidence_sha256"),
            ):
                if digest in sample:
                    confidence_path = root / sample[artifact]
                    if hash_file(confidence_path) != sample[digest]:
                        raise ValueError(f"Confidence SHA-256 mismatch for {confidence_path}")
            structure = read_prediction(coordinate_path, item, ligand, model)
        except (OSError, ValueError, KeyError, RuntimeError, TypeError) as error:
            yield row, None, str(error)
        else:
            yield row, structure, ""


def reference_results(base, ref, self_check, samples, ligand, sample_count=SAMPLE_COUNT):
    sample_rows = []
    for sample, prediction, parse_error in samples:
        row = {**base, **sample}
        try:
            if self_check["state"] != "passed":
                raise ValueError(self_check["reason"])
            if prediction is None:
                raise ValueError(parse_error)
            row.update(score_structure(prediction, ref, ligand))
            row["score_status"] = "scored"
        except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as error:
            row.update(score_status="unscorable", score_reason=str(error))
        sample_rows.append(row)
    row = base.copy()
    top1 = next((sample for sample in sample_rows if sample["rank"] == 1), None)
    if top1:
        row["top1_score_status"] = top1["score_status"]
        row["top1_score_reason"] = top1.get("score_reason", "")
        for field in (*METRICS, "rank", "sample_id", "cif", "confidence", "seed", "native_rank"):
            row[f"top1_{field}"] = top1.get(field)
    else:
        row["top1_score_status"] = "unscorable" if self_check["state"] != "passed" else "no_sample"
        row["top1_score_reason"] = (
            self_check["reason"] if self_check["state"] != "passed"
            else base.get("model_reason") or "No native rank 1 structure"
        )
    scored = [sample for sample in sample_rows if sample["score_status"] == "scored"]
    best_of = f"best_of_{sample_count}"
    row[f"{best_of}_scored_samples"] = len(scored)
    if scored:
        best = min(scored, key=lambda sample: (sample["ligand_rmsd"], sample["rank"]))
        for field in (*METRICS, "rank", "sample_id", "cif", "confidence", "seed", "native_rank"):
            row[f"best_available_{field}"] = best.get(field)
            if len(scored) == sample_count:
                row[f"{best_of}_{field}"] = best.get(field)
    return row, sample_rows


def check_reference(pose_id, reference, ligand, error):
    row = {"pose_id": pose_id, "symmetry_validated": ligand is not None}
    if reference is None:
        return {**row, "state": "unavailable", "reason": error}
    if ligand is None:
        # For a structure compared with itself, the identity reaches the RMSD lower bound.
        names = sorted(set(reference["ligand"]) | set(reference.get("ligand_missing_heavy_atoms", [])))
        ligand = {"atom_names": names, "automorphisms": [list(range(len(names)))]}
        row["symmetry_reason"] = error
    try:
        score = score_structure(reference, reference, ligand, self_match=True)
        if (max(score["ligand_rmsd"], score["rna_c1_rmsd"]) > SELF_TOLERANCE
                or score["contact_recall"] not in (None, 1.0)):
            return {**row, **score, "state": "failed", "reason": "Experimental self-score mismatch"}
        return {**row, **score, "state": "passed", "reason": ""}
    except (ValueError, KeyError, TypeError, np.linalg.LinAlgError) as error:
        return {**row, "state": "failed", "reason": str(error)}


def input_results(job, rows):
    result = {
        "state": job["state"],
        "reason": job.get("reason", ""),
        "n_samples_reported": len(job["samples"]),
    }
    for metric in ("top1", "best_of_5"):
        rmsd = f"{metric}_ligand_rmsd"
        scored = [row for row in rows if row.get(rmsd) is not None]
        result[f"n_references_scored_{metric}"] = len(scored)
        if scored:
            best = min(scored, key=lambda row: (row[rmsd], row["pose_id"]))
            result[f"{metric}_pose_id"] = best["pose_id"]
            for field in MODEL_SUMMARY_FIELDS:
                if field.startswith(f"{metric}_"):
                    result[field] = best.get(field, result.get(field))
    return result


def rate(success, n):
    return f"{success}/{n} ({100 * success / n:.1f}%)" if n else "N/A"


def median_rmsd(rows, field):
    return f"{median(row[field] for row in rows):.3f}" if rows else "N/A"


def build_summary(mapping, self_checks, reference_rows, comparisons, id_check, chemistry_errors,
                  ligand_preprocessing, environment):
    n = len(comparisons)
    counts = Counter(check["state"] for check in self_checks)
    checked = [row for row in self_checks if row["state"] == "passed"]
    max_ligand_error = max((row["ligand_rmsd"] for row in checked), default=None)
    max_rna_error = max((row["rna_c1_rmsd"] for row in checked), default=None)
    expected_samples = n * SAMPLE_COUNT
    pdb_count = len({row["pose_id"].split("/", 1)[0] for row in mapping})
    ligand_count = len({row["ligand_ccd"] for row in mapping})
    pose_count_by_input = Counter(row["n_references"] for row in comparisons)
    single_ref = pose_count_by_input[1]
    two_refs = pose_count_by_input[2]
    no_mapping = [row["pose_id"] for row in mapping if not row["input_id"]]
    incomplete = [
        row["pose_id"] for row in checked
        if row["n_reference_ligand_heavy_atoms"] < row["n_ligand_heavy_atoms"]
    ]
    lines = [
        "# RNA–ligand co-folding benchmark",
        "",
        f"The manifest contains {pdb_count} PDB entries, {len(mapping)} experimental poses, "
        f"and {ligand_count} ligand CCDs. It resolves to {n} unique chemical inputs. "
        f"{single_ref} inputs have one reference and {two_refs} have two.",
        "",
        f"Each model plans {expected_samples} structures at {SAMPLE_COUNT} samples per input "
        "with seed 42.",
        "",
        f"Experimental self-checks passed for {counts['passed']}/{len(mapping)} poses, "
        f"with {counts['failed']} failed and {counts['unavailable']} unavailable. "
        f"The RMSD tolerance was {SELF_TOLERANCE:g} Å.",
    ]
    unvalidated_symmetries = [row["pose_id"] for row in checked if not row["symmetry_validated"]]
    if unvalidated_symmetries:
        lines.extend([
            "",
            f"Identity atom correspondence was used for the self-checks of "
            f"{', '.join(unvalidated_symmetries)} while their ligand symmetry maps were unavailable.",
        ])
    if max_ligand_error is not None:
        lines.extend([
            "",
            f"The maximum passing self-check RMSDs were {max_ligand_error:.3g} Å for ligand and "
            f"{max_rna_error:.3g} Å for RNA C1′.",
        ])
    if (id_check and not id_check.get("missing_from_manifest")
            and not id_check.get("missing_from_id_list")):
        lines.extend(["", "The original ID list and the pose manifest have identical PDB ID sets."])
    for label, key in (
        ("PDB IDs missing from the manifest", "missing_from_manifest"),
        ("PDB IDs missing from the original ID list", "missing_from_id_list"),
    ):
        if id_check.get(key):
            lines.extend(["", f"{label} are {', '.join(id_check[key])}."])
    if no_mapping:
        lines.extend(["", f"Poses without a resolved chemical input are {', '.join(no_mapping)}."])
    if incomplete:
        lines.extend(["", f"Experimental ligand atoms were partially observed for {', '.join(incomplete)}."])
    lines.extend([
        "",
        "## Job status and Top-1",
        "",
        "| Model | Planned inputs | Complete | Failed | Unsupported | Unavailable | Running | Pending | "
        "Structures reported | Scorable inputs | Scorable poses | Success per planned input |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    model_labels = {"af3": "AF3", "boltz2": "Boltz-2"}
    for model in MODELS:
        states = Counter(row[f"{model}_state"] for row in comparisons)
        complete = states["complete"]
        failed = states["failed"] + states["invalid_status"]
        unsupported = states["unsupported"]
        unavailable = states["unavailable"] + states["missing_input"]
        running = states["running"]
        pending = n - complete - failed - unsupported - unavailable - running
        structures = sum(row[f"{model}_n_samples_reported"] for row in comparisons)
        scorable = sum(row.get(f"{model}_top1_ligand_rmsd") is not None for row in comparisons)
        scorable_poses = sum(
            row["model"] == model and row.get("top1_ligand_rmsd") is not None for row in reference_rows
        )
        successes = sum(bool(row.get(f"{model}_top1_success")) for row in comparisons)
        lines.append(
            f"| {model_labels[model]} | {n} | {complete} | {failed} | {unsupported} | {unavailable} | "
            f"{running} | {pending} | {structures}/{expected_samples} | {scorable} | {scorable_poses} | "
            f"{rate(successes, n)} |"
        )

    for metric, title in (("top1", "Top-1"), ("best_of_5", "Best-of-5")):
        rmsd = f"{metric}_ligand_rmsd"
        paired = [
            row for row in comparisons if all(row.get(f"{model}_{rmsd}") is not None for model in MODELS)
        ]
        lines.extend([
            "",
            f"## {title} paired comparison",
            "",
            f"{len(paired)} unique inputs have scores from both models.",
            "",
            "| Model | Scorable inputs | Success per planned input | Paired success | "
            "Paired median ligand RMSD (Å) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for model in MODELS:
            success = f"{model}_{metric}_success"
            all_successes = sum(bool(row.get(success)) for row in comparisons)
            paired_successes = sum(bool(row.get(success)) for row in paired)
            scorable = sum(row.get(f"{model}_{rmsd}") is not None for row in comparisons)
            lines.append(
                f"| {model_labels[model]} | {scorable} | {rate(all_successes, n)} | "
                f"{rate(paired_successes, len(paired))} | {median_rmsd(paired, f'{model}_{rmsd}')} |"
            )

    model_versions = [
        f"{model_labels[model]} {meta['version']} uses `{Path(meta['checkpoint']).name}`."
        for model, meta in environment.get("models", {}).items()
        if model in model_labels and meta.get("version") and meta.get("checkpoint")
    ]
    if model_versions:
        lines.extend([
            "", "## Model versions", "",
            " ".join(model_versions) + " [Environment and checkpoint hashes](environment.json)",
        ])

    if chemistry_errors or ligand_preprocessing:
        lines.extend(["", "## Ligand chemistry"])
    if chemistry_errors:
        lines.extend([
            "",
            "These CCD ligands could not be represented as validated model inputs with their "
            "deposited atoms, bonds, and formal charges.",
        ])
        for ccd, message in sorted(chemistry_errors.items()):
            lines.extend(["", f"- **{ccd}**. {message}"])
    if ligand_preprocessing:
        observations = ligand_preprocessing["observations"]
        maximum_angles = ", ".join(
            f"{model_labels[row['model']]} {max(map(abs, row['torsion_degrees'].values())):.2f}°"
            for row in observations
        )
        lines.extend([
            "",
            "Both model inputs for 21CC/C use the same directional Kekulé SMILES for PP9. Its "
            "four CCD Z labels round-trip with aromaticity perception disabled. The installed "
            "preprocessors perceive these bonds as aromatic and produced cis-like geometry at "
            f"all four sites. The largest absolute torsion for each preprocessor was {maximum_angles}. "
            "These measurements describe the conformers supplied by preprocessing.",
            " [Native ligand preprocessing validation](ligand_preprocessing_validation.json)",
        ])

    failed_jobs = Counter(
        (model_labels[model], row[f"{model}_state"], (row.get(f"{model}_reason") or "").partition("\n")[0])
        for model in MODELS for row in comparisons
        if row[f"{model}_state"] in {"failed", "unsupported", "missing_input", "unavailable", "invalid_status"}
    )
    score_errors = Counter(
        (model_labels[row["model"]], row.get("top1_score_reason") or "No native rank 1 score")
        for row in reference_rows
        if row["model_state"] == "complete" and row.get("top1_ligand_rmsd") is None
    )
    if failed_jobs or score_errors:
        lines.extend([
            "", "## Run and scoring diagnostics", "",
            "The input comparison and reference tables contain the complete recorded diagnostics.",
        ])
        for (model, state, reason), frequency in failed_jobs.most_common():
            message = " ".join((reason or "No recorded reason").split())
            unit = "input" if frequency == 1 else "inputs"
            lines.extend(["", f"- {model} recorded {state} for {frequency} {unit}. {message}"])
        for (model, reason), frequency in score_errors.most_common():
            message = " ".join(reason.split())
            lines.extend(["", f"- {model} Top-1 scoring failed for {frequency} poses. {message}"])

    lines.extend([
        "",
        "## Scoring",
        "",
        "The models received the full RNA CCD sequences and one target ligand per input. "
        "Experimental coordinates were reserved for evaluation. The scorer checks recorded "
        "coordinate and confidence hashes before evaluating samples.",
        "",
        "Top-1 uses each model's native confidence rank. Best-of-5 requires scores for all five "
        "native-ranked samples against a reference. The reference table also records the best "
        "available score when fewer samples can be scored. Each input contributes once per model "
        "and metric, using the lowest available RMSD across its experimental references.",
        "",
        "The rigid fit uses common C1′ coordinates across the full RNA receptor. Identical RNA "
        "copy assignments minimize RNA RMSD. Ties within numerical precision favor more matched "
        "atoms, then chain order. The same transform is applied to the ligand, and "
        "stereochemistry-preserving CCD atom permutations minimize heavy-atom RMSD over "
        "experimentally observed atoms. Success requires ligand RMSD < 2.0 Å. Contact recall is the "
        "fraction of experimental RNA residues within 4.0 Å of the ligand that contact the "
        "predicted ligand at the same sequence positions.",
        "",
        "## Files",
        "",
        "- [Input and experimental pose mapping](input_reference_map.csv)",
        "- [Reference scores and diagnostics](reference_scores.csv)",
        "- [Scores for individual model samples](sample_scores.csv)",
        "- [Input-level model comparison and run status](input_comparison.csv)",
        "- [Experimental self-checks](self_checks.csv)",
        "",
    ])
    return "\n".join(lines)


def run(root):
    data = root / "data" / "rl_benchmark"
    results = root / "results" / "rl_benchmark"
    results.mkdir(parents=True, exist_ok=True)
    prepared = read_json(data / "prepared.json")
    inputs = prepared["inputs"]
    references = prepared["references"]
    pose_failures = prepared.get("pose_failures", {})
    pose_inputs = {pose_id: item for item in inputs for pose_id in item["poses"]}
    with (root / "data" / "rl_pose_manifest.csv").open(newline="") as stream:
        manifest = list(csv.DictReader(stream))

    model_input_path = data / "model_inputs.json"
    model_inputs = read_json(model_input_path) if model_input_path.exists() else {}
    chemistry_errors = model_inputs.get("ligand_errors", {})
    model_preparations = model_inputs.get("inputs", {})
    ligands = {
        ccd: (None, chemistry_errors[ccd]) if ccd in chemistry_errors else load_ligand(data, ccd)
        for ccd in sorted({row["ligand_ccd"] for row in manifest})
    }
    mapping, self_checks = [], {}
    for row in manifest:
        pose = row["pose_id"]
        item = pose_inputs.get(pose, {})
        ref = references.get(pose)
        ligand, ligand_error = ligands[row["ligand_ccd"]]
        prep_reason = pose_failures.get(pose, "") if ref is None else ""
        mapping.append({
            **row, "input_id": item.get("id", ""), "n_rna_chains": len(item.get("chains", [])),
            "pdb_id": pose.split("/", 1)[0], "ligand_asym_id": pose.split("/", 1)[1],
            "ligand_operator_id": ref.get("ligand_operator_id") if ref else None,
            "ligand_altloc": ref.get("ligand_altloc") if ref else None,
            "reference_coordinates_available": ref is not None,
            "preparation_reason": prep_reason,
            "rna_ccd_sequences": json.dumps(item["chains"], separators=(",", ":")) if item else "",
        })
        self_checks[pose] = check_reference(
            pose, ref, ligand, prep_reason or ligand_error or "No prepared experimental coordinates"
        )

    comparisons = {
        item["id"]: {
            "input_id": item["id"], "ligand_ccd": item["ligand_ccd"],
            "n_references": len(item["poses"]), "pose_ids": "|".join(item["poses"]),
            "n_rna_chains": len(item["chains"]),
        } for item in inputs
    }
    reference_rows, sample_rows = [], []
    for model in MODELS:
        scored_poses = set()
        for item in inputs:
            input_id = item["id"]
            job = load_job(results / model / input_id, model_preparations.get(input_id, {}).get(model))
            ligand, ligand_error = ligands[item["ligand_ccd"]]
            samples = list(score_samples(root, job, item, model, ligand, ligand_error))
            model_reference_rows = []
            for pose in item["poses"]:
                base = {
                    "pose_id": pose, "input_id": input_id, "ligand_ccd": item["ligand_ccd"],
                    "model": model, "model_state": job["state"], "model_reason": job.get("reason", ""),
                }
                row, rows = reference_results(
                    base, references.get(pose), self_checks[pose], samples, ligand
                )
                model_reference_rows.append(row)
                sample_rows.extend(rows)
                scored_poses.add(pose)
            reference_rows.extend(model_reference_rows)
            comparisons[input_id].update({
                f"{model}_{field}": value
                for field, value in input_results(job, model_reference_rows).items()
            })
        for row in mapping:
            pose = row["pose_id"]
            if pose not in scored_poses:
                reference_rows.append({
                    "pose_id": pose, "ligand_ccd": row["ligand_ccd"], "model": model,
                    "model_state": "unresolved_input", "top1_score_status": "unscorable",
                    "top1_score_reason": row["preparation_reason"] or "No resolved benchmark input",
                    "best_of_5_scored_samples": 0,
                })

    manifest_order = {row["pose_id"]: index for index, row in enumerate(manifest)}
    reference_rows.sort(key=lambda row: (manifest_order[row["pose_id"]], MODELS.index(row["model"])))
    sample_rows.sort(key=lambda row: (manifest_order[row["pose_id"]], MODELS.index(row["model"]), row["rank"]))
    input_rows = list(comparisons.values())
    base_fields = ("pose_id", "input_id", "ligand_ccd", "model", "model_state", "model_reason")
    summary_fields = ("sample_id", "cif", "confidence", *METRICS)
    best_fields = ("rank", *summary_fields)
    write_csv(results / "input_reference_map.csv", mapping, (
        *MANIFEST_FIELDS, "pdb_id", "ligand_asym_id", "ligand_operator_id", "ligand_altloc",
        "input_id", "n_rna_chains", "rna_ccd_sequences",
        "reference_coordinates_available", "preparation_reason",
    ))
    write_csv(results / "self_checks.csv", self_checks.values(), (
        "pose_id", "state", "reason", "symmetry_validated", "symmetry_reason", *METRICS,
    ))
    write_csv(results / "sample_scores.csv", sample_rows, (
        *base_fields, "rank", "sample_id", "cif", "confidence", "score_status", "score_reason", *METRICS,
    ))
    write_csv(results / "reference_scores.csv", reference_rows, (
        *base_fields, "top1_score_status", "top1_score_reason",
        *(f"top1_{field}" for field in summary_fields),
        "best_of_5_scored_samples",
        *(f"best_of_5_{field}" for field in best_fields),
        *(f"best_available_{field}" for field in best_fields),
    ))
    write_csv(results / "input_comparison.csv", input_rows, (
        "input_id", "ligand_ccd", "n_rna_chains", "n_references", "pose_ids",
        *(f"{model}_{field}" for model in MODELS for field in MODEL_SUMMARY_FIELDS),
    ))
    validation = results / "ligand_preprocessing_validation.json"
    ligand_preprocessing = read_json(validation) if validation.exists() else {}
    environment_path = results / "environment.json"
    environment = read_json(environment_path) if environment_path.exists() else {}
    write_markdown(
        results / "summary.md",
        build_summary(
            mapping, list(self_checks.values()), reference_rows, input_rows,
            prepared.get("id_check", {}), chemistry_errors, ligand_preprocessing, environment,
        ),
    )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    arguments = parser.parse_args()
    results = run(arguments.root.resolve())
    print(f"Score tables and summary saved in {results}")


if __name__ == "__main__":
    main()
