"""Score all saved RNA–ligand candidates on experimental pockets and interfaces."""

import argparse
from collections import defaultdict
import csv
import multiprocessing
from pathlib import Path

import numpy as np
from rdkit import Chem, RDConfig
from rdkit.Chem import ChemicalFeatures
from scipy.spatial.distance import cdist

import gemmi
import json
from hashlib import sha256
from rl_score import C1, cif_rows, fit_rna, load_ligand, read_json, read_prediction, rigid_fit


ARMS = {"af3_query_4x5": "af3_single", "af3_msa_4x5": "af3_msa", "boltz2_query_4x5": "boltz2_single"}
POCKET_RADIUS = 10.0
CONTACT_CUTOFF = 4.0
ROOT = Path(__file__).resolve().parents[1]
STATE = {}


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def rna_part(name):
    if "'" in name:
        return "sugar"
    if (name.startswith(("P", "OP")) or name in {"O1P", "O2P", "O3P"}
            or (len(name) == 3 and name[:2] in {"O1", "O2", "O3"} and name[-1] in "ABGC")):
        return "phosphate"
    if name[-1:].isdigit():
        return "base"
    return "other"


def feature_instances(ligand, factory):
    mol = Chem.MolFromSmiles(ligand["smiles"])
    ordering = ligand["smiles_atom_to_ccd"]
    if mol is None or mol.GetNumAtoms() != len(ordering):
        raise ValueError("Ligand atom mapping is inconsistent")
    by_name = defaultdict(set)
    for f in factory.GetFeaturesForMol(mol):
        members = sorted(ordering[i] for i in f.GetAtomIds())
        instance = f.GetFamily() + "(" + ",".join(members) + ")"
        for atom in members:
            by_name[atom].add(instance)
    return [sorted(by_name[name]) or ["Other(" + name + ")"] for name in ligand["atom_names"]]


def pair_indices(rna_xyz, lig_xyz, cutoff):
    # The box only prunes provably distant RNA atoms; it can include any residue.
    in_box = ((rna_xyz >= lig_xyz.min(0) - cutoff) & (rna_xyz <= lig_xyz.max(0) + cutoff)).all(1)
    active = np.flatnonzero(in_box)
    i, j = np.nonzero(cdist(rna_xyz[active], lig_xyz) <= cutoff)
    return active[i], j


def contact_fingerprints(context, ri, li):
    residues = set()
    fingerprints = set()
    for r, l in zip(ri, li):
        chain, pos, atom = context["keys"][r]
        residues.add((chain, pos))
        for group in context["features"][l]:
            fingerprints.add((chain, pos, rna_part(atom), group))
    return residues, fingerprints


def pocket_mask(keys, xyz, ligand_xyz):
    """Expand heavy-atom hits within 10 Å to complete experimental residues."""
    indices, _ = pair_indices(xyz, ligand_xyz, POCKET_RADIUS)
    members = {keys[i][:2] for i in indices}
    return np.array([k[:2] in members for k in keys], dtype=bool), len(members)


def rmsd_after_fit(moving, fixed, rotation, translation):
    error = moving @ rotation + translation - fixed
    return np.sqrt(np.mean(np.sum(error ** 2, axis=1)))


def ref_context(reference, ligand, features):
    names = ligand["atom_names"]
    # Current benchmark has full experimental ligand coverage on all scored poses.
    # Stop on partial coverage rather than ignoring a potentially broken automorphism.
    if set(reference["ligand"]) != set(names):
        raise ValueError("Reference has partial or unexpected ligand atoms")
    lxyz = np.asarray([reference["ligand"][n] for n in names])
    keys, coords = [], []
    for c, chain in enumerate(reference["chains"]):
        for p, atoms in chain["residues"].items():
            for name, coord in atoms.items():
                keys.append((c, p, name))
                coords.append(coord)
    xyz = np.asarray(coords)
    context = dict(keys=keys, xyz=xyz, lxyz=lxyz, reference=reference, ligand=ligand, features=features)
    ri, li = pair_indices(xyz, lxyz, CONTACT_CUTOFF)
    contacts, fingerprints = contact_fingerprints(context, ri, li)
    pocket, size = pocket_mask(keys, xyz, lxyz)
    c1 = np.array([atom == C1 for c, p, atom in keys])
    context.update(native_res=contacts, native_features=fingerprints, pocket=pocket, c1=c1,
                   size=size, reference_min_distance=cdist(xyz, lxyz).min())
    return context


def evaluate(pred, context):
    ref, ligand = context["reference"], context["ligand"]
    rec, rotation, translation, assignment, _ = fit_rna(pred["chains"], ref["chains"])
    mapped_res = [pred["chains"][i]["residues"] for i in assignment]
    missing = [np.nan] * 3
    moving = np.asarray([mapped_res[c].get(p, {}).get(atom, missing) for c, p, atom in context["keys"]])
    fixed = context["xyz"]
    known = np.isfinite(moving[:, 0])
    heavy = known & context["pocket"]
    pc1 = heavy & context["c1"]
    if pc1.sum() < 3:
        raise ValueError("Too few common C1 atoms")
    _, lr, lt = rigid_fit(moving[pc1], fixed[pc1])
    p_lig = np.asarray([pred["ligand"][n] for n in ligand["atom_names"]])
    permutations = np.asarray(ligand["automorphisms"])
    fixed_lig = context["lxyz"]

    def aligned(rr, tt):
        residuals = (p_lig @ rr + tt)[permutations] - fixed_lig
        return np.sqrt(np.square(residuals).sum(-1).mean(-1))

    rmsds = aligned(rotation, translation)
    best_idx = int(np.argmin(rmsds))
    best_perm = permutations[best_idx]
    ri, li = pair_indices(moving, p_lig[best_perm], CONTACT_CUTOFF)
    pred_res, pred_feat = contact_fingerprints(context, ri, li)
    native_res, native_feat = context["native_res"], context["native_features"]
    # Minimum distance includes predicted RNA atoms without an experimental match.
    full = [x for chain in mapped_res for res in chain.values() for x in res.values()]
    return dict(
        rna_rmsd=rec, pocket_rmsd=rmsd_after_fit(moving[heavy], fixed[heavy], rotation, translation),
        ligand_rmsd=rmsds[best_idx], pocket_local_rmsd=rmsd_after_fit(moving[heavy], fixed[heavy], lr, lt),
        ligand_local_rmsd=aligned(lr, lt).min(),
        centroid_distance=np.linalg.norm((p_lig @ lr + lt).mean(0) - fixed_lig.mean(0)),
        min_distance=cdist(full, p_lig).min(), reference_min_distance=context["reference_min_distance"],
        pocket_residues=context["size"], matched_c1=int(pc1.sum()), matched_heavy=int(heavy.sum()),
        reference_residues=len(native_res), recovered_residues=len(native_res & pred_res),
        reference_features=len(native_feat), recovered_features=len(native_feat & pred_feat),
    )


def ligand_plddt(path):
    block = gemmi.cif.read_file(str(path)).sole_block()
    cols = ["label_seq_id", "type_symbol", "B_iso_or_equiv", "pdbx_PDB_model_num"]
    values = [float(v) for pos, elem, v, model in cif_rows(block, "_atom_site.", cols)
              if model == "1" and not pos and elem.upper() not in {"H", "D", "T"}]
    if not values or not all(0 <= v <= 100 for v in values):
        raise ValueError("Missing or invalid ligand atom confidence")
    return float(np.mean(values))


def score_file(rows):
    first = rows[0]
    item = STATE["items"][first["input_id"]]
    ligand = STATE["contexts"][first["pose_id"]]["ligand"]
    path = STATE["root"] / first["cif"]
    pred = read_prediction(path, item, ligand, first["model"])
    plddt = ligand_plddt(path)
    scores = []
    for row in rows:
        results = evaluate(pred, STATE["contexts"][row["pose_id"]])
        for old, new in (("ligand_rmsd", "ligand_rmsd"), ("rna_c1_rmsd", "rna_rmsd")):
            if abs(float(row[old]) - results[new]) > 1e-7:
                raise ValueError(f"Global RMSD mismatch at {row['pose_id']}, {old}")
        if not np.isfinite(list(results.values())).all():
            raise ValueError("Nonfinite metric")
        scores.append(dict(
            condition=ARMS[row["arm"]], complex_id=row["input_id"],
            reference_id=row["pose_id"].replace("/", "_"), ligand_ccd=row["ligand_ccd"],
            receptor_id=STATE["receptors"][row["input_id"]], rank=int(row["rank"]),
            seed=int(row["seed"]), sample_index=int(row["native_rank"]),
            has_homologs=int(row["msa_has_homologs"] == "True"),
            confidence=float(row["confidence"]), ligand_plddt=plddt, **results))
    return scores


def prepare(root):
    data = root / "data/rl_benchmark"
    prepared = read_json(data / "prepared.json")
    rows = read_rows(root / "results/rl_benchmark_50/sample_scores.csv")
    if len(rows) != 11100 or any(r["score_status"] != "scored" or r["pool_verified"] != "True" for r in rows):
        raise ValueError("The verified 50-candidate benchmark is incomplete")
    targets = {r["input_id"] for r in rows}
    items = {i["id"]: i for i in prepared["inputs"] if i["id"] in targets}
    # Use sequence and copy multiplicity only for equality. Publish opaque groups.
    digests = {k: sha256(json.dumps(sorted(i["chains"]), separators=(",", ":")).encode()).hexdigest()
               for k, i in items.items()}
    ordered = sorted(set(digests.values()))
    if (len(targets), len(ordered)) != (67, 48):
        raise ValueError("Unexpected complex or receptor count")
    receptors = {k: f"R{ordered.index(h) + 1:02d}" for k, h in digests.items()}
    factory = ChemicalFeatures.BuildFeatureFactory(str(Path(RDConfig.RDDataDir) / "BaseFeatures.fdef"))
    contexts, ligands, checks = {}, {}, []
    for pose in sorted({r["pose_id"] for r in rows}):
        ref = prepared["references"][pose]
        code = ref["ligand_ccd"]
        if code not in ligands:
            ligand, err = load_ligand(data, code)
            if err:
                raise ValueError(err)
            ligands[code] = ligand, feature_instances(ligand, factory)
        ctx = contexts[pose] = ref_context(ref, *ligands[code])
        check = evaluate(ref, ctx)
        if (max(v for k, v in check.items() if k.endswith("rmsd")) >= 1e-6 or
                any(check["reference_" + key] != check["recovered_" + key] for key in ("features", "residues"))):
            raise ValueError(f"Self-score failed at {pose}")
        checks.append(dict(reference_id=pose.replace("/", "_"), ligand_ccd=code,
                           pocket_radius=POCKET_RADIUS, contact_cutoff=CONTACT_CUTOFF,
                           pocket_residues=ctx["size"], pocket_heavy=int(ctx["pocket"].sum()),
                           pocket_c1=check["matched_c1"], reference_min_distance=check["min_distance"]))
    STATE.update(root=root, items=items, contexts=contexts, receptors=receptors)
    groups = defaultdict(list)
    for r in rows:
        groups[r["arm"], r["input_id"], int(r["rank"])].append(r)
    if len(contexts) != 74 or len(groups) != 10050:
        raise ValueError("Unexpected reference or candidate count")
    if any(len({r["cif"] for r in group}) != 1 for group in groups.values()):
        raise ValueError("A candidate maps to more than one structure file")
    if len({r["cif"] for r in rows}) != len(groups):
        raise ValueError("Non-unique candidate paths")
    return list(groups.values()), checks


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.10f}" if isinstance(v, (float, np.floating)) else v
                             for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="Benchmark working tree with saved predictions")
    parser.add_argument("--output", type=Path, default=ROOT / "recomputed/data")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs, checks = prepare(args.root.resolve())
    print(f"Validated {len(checks)} reference self-scores", flush=True)
    scores = []
    with multiprocessing.get_context("fork").Pool(args.workers) as pool:
        for n, result in enumerate(pool.imap_unordered(score_file, jobs, chunksize=8), 1):
            scores.extend(result)
            if n % 2000 == 0:
                print(f"{n}/{len(jobs)} candidates", flush=True)
    order = list(ARMS.values())
    scores.sort(key=lambda r: (order.index(r["condition"]), r["complex_id"], r["rank"], r["reference_id"]))
    args.output.mkdir(exist_ok=True, parents=True)
    save(args.output / "candidate-scores-10a.csv", scores)
    save(args.output / "reference-pockets-10a.csv", checks)
    print(f"Scored {len(jobs)} candidates against {len(checks)} references ({len(scores)} comparisons)")


if __name__ == "__main__":
    main()
