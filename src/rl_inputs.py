"""Validate ligand CCD chemistry and build matched AF3 and Boltz-2 inputs."""

import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import string
import subprocess
import tempfile

import gemmi
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, rdMolTransforms
import yaml


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "rl_benchmark"
CANONICAL = frozenset("ACGU")
MAX_MATCHES = 65537
KEKULE_SANITIZATION = Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_SETAROMATICITY


def write_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        out.write(value)
    Path(out.name).replace(path)


def write_json(path, value):
    write_text(path, json.dumps(value, indent=2) + "\n")


def cif_rows(block, prefix, fields):
    return [
        tuple(gemmi.cif.as_string(cell) for cell in row)
        for row in block.find(prefix, fields.split())
    ]


def ccd_graph(block, *, aromatic=True):
    molecule = Chem.RWMol()
    atom_names = {}
    ideal = []
    for name, symbol, charge, stereo, *xyz in cif_rows(
        block,
        "_chem_comp_atom.",
        "atom_id type_symbol charge pdbx_stereo_config "
        "pdbx_model_Cartn_x_ideal pdbx_model_Cartn_y_ideal pdbx_model_Cartn_z_ideal",
    ):
        atom = Chem.Atom(symbol.title() if symbol != "D" else "H")
        if symbol == "D":
            atom.SetIsotope(2)
        atom.SetFormalCharge(int(charge))
        atom.SetProp("ccd_name", name)
        atom.SetProp("ccd_stereo", stereo)
        atom_names[name] = molecule.AddAtom(atom)
        ideal.append(xyz)

    orders = {
        "SING": Chem.BondType.SINGLE,
        "DOUB": Chem.BondType.DOUBLE,
        "TRIP": Chem.BondType.TRIPLE,
        "AROM": Chem.BondType.AROMATIC,
    }
    for first, second, order, stereo in cif_rows(
        block, "_chem_comp_bond.", "atom_id_1 atom_id_2 value_order pdbx_stereo_config"
    ):
        i, j = atom_names[first], atom_names[second]
        molecule.AddBond(i, j, orders[order])
        molecule.GetBondBetweenAtoms(i, j).SetProp("ccd_stereo", stereo)
    if not atom_names:
        raise ValueError("empty CCD atom table")
    try:
        Chem.SanitizeMol(
            molecule,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL if aromatic else KEKULE_SANITIZATION,
        )
    except Chem.AtomValenceException as exc:
        descriptions = []
        for problem in Chem.DetectChemistryProblems(molecule):
            if problem.GetType() == "AtomValenceException":
                atom = molecule.GetAtomWithIdx(problem.GetAtomIdx())
                order_sum = sum(bond.GetBondTypeAsDouble() for bond in atom.GetBonds())
                descriptions.append(
                    f"{atom.GetProp('ccd_name')} ({atom.GetSymbol()}, formal charge "
                    f"{atom.GetFormalCharge()}, bond order sum {order_sum:g})"
                )
        raise ValueError(
            f"RDKit rejected unchanged CCD valence at {', '.join(descriptions)}: {exc}"
        ) from exc
    if all(all(xyz) for xyz in ideal):
        conformer = Chem.Conformer(molecule.GetNumAtoms())
        for i, xyz in enumerate(ideal):
            conformer.SetAtomPosition(i, tuple(map(float, xyz)))
        molecule.AddConformer(conformer)
    molecule = Chem.RemoveAllHs(molecule, sanitize=aromatic)
    if not aromatic:
        Chem.SanitizeMol(molecule, sanitizeOps=KEKULE_SANITIZATION)
    if len(Chem.GetMolFrags(molecule)) != 1 or not molecule.GetNumAtoms():
        raise ValueError("CCD entry does not describe one connected heavy-atom molecule")
    if Chem.GetFormalCharge(molecule) != int(
        gemmi.cif.as_string(block.find_value("_chem_comp.pdbx_formal_charge"))
    ):
        raise ValueError("CCD component formal charge differs from sum of atom charges")
    return molecule


def e_z(bond):
    if bond.HasProp("_CIPCode"):
        return bond.GetProp("_CIPCode")
    return {Chem.BondStereo.STEREOE: "E", Chem.BondStereo.STEREOZ: "Z"}.get(bond.GetStereo(), "")


def assign_cip(molecule):
    Chem.AssignStereochemistry(molecule, cleanIt=True, force=True)
    Chem.AssignCIPLabels(molecule)


def stereo_matches(reference, candidate, match):
    for atom, index in zip(reference.GetAtoms(), match, strict=True):
        other = candidate.GetAtomWithIdx(index)
        if atom.HasProp("ccd_stereo"):
            expected = atom.GetProp("ccd_stereo")
        else:
            expected = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else ""
        actual = other.GetProp("_CIPCode") if other.HasProp("_CIPCode") else ""
        if (expected if expected in {"R", "S", "r", "s"} else "") != actual:
            return False
    for bond in reference.GetBonds():
        other = candidate.GetBondBetweenAtoms(
            match[bond.GetBeginAtomIdx()], match[bond.GetEndAtomIdx()]
        )
        expected = bond.GetProp("ccd_stereo") if bond.HasProp("ccd_stereo") else e_z(bond)
        if (expected if expected in {"E", "Z"} else "") != e_z(other):
            return False
    return True


def atom_signature(atom):
    return (
        atom.GetAtomicNum(), atom.GetIsotope(), atom.GetFormalCharge(),
        atom.GetTotalNumHs(), atom.GetIsAromatic(),
    )


def matching_graphs(reference, candidate, use_chirality=False):
    if (reference.GetNumAtoms(), reference.GetNumBonds()) != (
        candidate.GetNumAtoms(), candidate.GetNumBonds()
    ):
        return []
    signatures = [atom_signature(a) for a in reference.GetAtoms()]
    other = [atom_signature(a) for a in candidate.GetAtoms()]
    matches = candidate.GetSubstructMatches(
        reference, uniquify=False, useChirality=use_chirality, maxMatches=MAX_MATCHES
    )
    if len(matches) == MAX_MATCHES:
        raise ValueError("atom mapping exceeded the symmetry enumeration limit")
    return [
        match for match in matches
        if all(signature == other[index] for signature, index in zip(signatures, match, strict=True))
    ]


def ccd_stereo_smiles(reference):
    molecule = Chem.Mol(reference)
    if molecule.GetNumConformers():
        Chem.AssignStereochemistryFrom3D(molecule)
    for bond in molecule.GetBonds():
        if bond.GetProp("ccd_stereo") not in {"E", "Z"}:
            bond.SetStereo(Chem.BondStereo.STEREONONE)
    for atom in molecule.GetAtoms():
        if atom.GetProp("ccd_stereo") in {"R", "S", "r", "s"}:
            if atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
                atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
        else:
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    assign_cip(molecule)
    for atom in molecule.GetAtoms():
        expected = atom.GetProp("ccd_stereo")
        if atom.HasProp("_CIPCode") and expected in {"R", "S", "r", "s"}:
            if atom.GetProp("_CIPCode") != expected:
                atom.InvertChirality()
    return Chem.MolToSmiles(molecule, isomericSmiles=True)


def symmetry(molecule):
    """Enumerate stereochemistry-preserving automorphisms and terminal oxo resonance."""
    graph = Chem.RWMol(molecule)
    for center in graph.GetAtoms():
        if center.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            continue
        exchangeable = []
        for atom in center.GetNeighbors():
            if atom.GetAtomicNum() != 8 or atom.GetDegree() != 1 or atom.GetTotalNumHs():
                continue
            bond = graph.GetBondBetweenAtoms(center.GetIdx(), atom.GetIdx())
            if (atom.GetFormalCharge(), bond.GetBondType()) in {
                (0, Chem.BondType.DOUBLE), (-1, Chem.BondType.SINGLE)
            }:
                exchangeable.append((atom, bond))
        if {atom.GetFormalCharge() for atom, _ in exchangeable} == {-1, 0}:
            for atom, bond in exchangeable:
                atom.SetFormalCharge(0)
                atom.SetNoImplicit(True)
                bond.SetBondType(Chem.BondType.SINGLE)
    graph.UpdatePropertyCache(strict=False)
    matches = matching_graphs(graph, graph, use_chirality=True)
    if not matches:
        raise ValueError("ligand symmetry enumeration did not recover identity")
    return sorted(set(matches))


def select_smiles(block, reference):
    descriptors = cif_rows(block, "_pdbx_chem_comp_descriptor.", "type program descriptor")
    candidates = [
        (f"{program} {kind}", smiles)
        for kind, program, smiles in sorted(
            descriptors, key=lambda row: (row[0] != "SMILES_CANONICAL", row[1])
        )
        if kind in {"SMILES_CANONICAL", "SMILES"}
    ]
    candidates.append(("CCD atoms, bonds and stereochemistry", None))
    for source, smiles in candidates:
        if smiles is None:
            smiles = ccd_stereo_smiles(reference)
        parsed = Chem.MolFromSmiles(smiles)
        if parsed is None:
            continue
        smiles = Chem.MolToSmiles(parsed, isomericSmiles=True)
        parsed = Chem.MolFromSmiles(smiles)
        assign_cip(parsed)
        for match in matching_graphs(reference, parsed):
            if stereo_matches(reference, parsed, match):
                return source, smiles, parsed, match
    declared_stereobonds = [
        f"{bond.GetBeginAtom().GetProp('ccd_name')}/{bond.GetEndAtom().GetProp('ccd_name')} "
        f"{bond.GetProp('ccd_stereo')}"
        for bond in reference.GetBonds() if bond.GetProp("ccd_stereo") in {"E", "Z"}
    ]
    detail = f"; CCD stereobonds: {', '.join(declared_stereobonds)}" if declared_stereobonds else ""
    raise ValueError(f"no isomeric SMILES matched CCD atoms, bonds, charges and stereo{detail}")


def kekule_stereo_smiles(block, reference):
    """Retain explicit Z/E on Kekulé bonds that the model parsers aromatize."""
    raw = ccd_graph(block, aromatic=False)
    if any(atom.GetProp("ccd_stereo") in {"R", "S", "r", "s"} for atom in raw.GetAtoms()):
        raise ValueError("cannot independently reconstruct CCD atom stereo")
    directions = {}
    for bond in raw.GetBonds():
        expected = bond.GetProp("ccd_stereo")
        if expected not in {"E", "Z"}:
            continue
        endpoints = bond.GetBeginAtom(), bond.GetEndAtom()
        picks = []
        for atom, partner in (endpoints, endpoints[::-1]):
            options = sorted(
                (a for a in atom.GetNeighbors() if a.GetIdx() != partner.GetIdx()),
                key=lambda a: a.GetAtomicNum(), reverse=True,
            )
            if not options or (len(options) > 1 and options[0].GetAtomicNum() == options[1].GetAtomicNum()):
                raise ValueError("requires a unique CIP neighbor by atomic number")
            picks.append(options[0].GetIdx())
        bond.SetStereoAtoms(*picks)
        bond.SetStereo(Chem.BondStereo.STEREOZ if expected == "Z" else Chem.BondStereo.STEREOE)
        directions[bond.GetIdx()] = (picks[0], bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), picks[1])
    if not directions:
        raise ValueError("no declared CCD double bond stereo")
    Chem.SetDoubleBondNeighborDirections(raw)
    smiles = Chem.MolToSmiles(raw, canonical=False, isomericSmiles=True, kekuleSmiles=True)
    atom_order = ast.literal_eval(raw.GetProp("_smilesAtomOutputOrder"))
    match = tuple(atom_order.index(i) for i in range(raw.GetNumAtoms()))
    declared = Chem.MolFromSmiles(smiles, sanitize=False)
    Chem.SanitizeMol(declared, sanitizeOps=KEKULE_SANITIZATION)
    Chem.SetBondStereoFromDirections(declared)
    Chem.AssignStereochemistry(declared, cleanIt=False, force=True)
    Chem.AssignCIPLabels(declared)
    if match not in matching_graphs(raw, declared) or not stereo_matches(raw, declared, match):
        raise ValueError("Kekulé isomeric SMILES did not round-trip exact CCD chemistry")
    parsed = Chem.MolFromSmiles(smiles)
    if parsed is None or match not in matching_graphs(reference, parsed):
        raise ValueError("model aromatic perception changed CCD chemistry")
    torsions = validate_aromatic_conformer(parsed, raw, directions, match)
    source = "CCD Kekulé isomeric SMILES with aromatic normalization"
    return source, smiles, parsed, match, torsions


def validate_aromatic_conformer(parsed, raw, directions, match):
    molecule = Chem.AddHs(parsed)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(molecule, params) < 0:
        raise ValueError("could not validate implicit aromatic stereo by conformer generation")
    torsions = {}
    for bond_index, atoms in directions.items():
        bond = raw.GetBondWithIdx(bond_index)
        mapped = tuple(match[atom] for atom in atoms)
        parsed_bond = parsed.GetBondBetweenAtoms(mapped[1], mapped[2])
        if not parsed_bond.GetIsAromatic():
            raise ValueError("the model parser erased stereo of a nonaromatic double bond")
        measured = rdMolTransforms.GetDihedralDeg(molecule.GetConformer(), *mapped)
        expected = bond.GetProp("ccd_stereo")
        if not math.isfinite(measured) or (abs(measured) < 90) != (expected == "Z"):
            raise ValueError(f"aromatic conformer did not retain CCD {expected} at {atoms[1:3]}")
        key = "/".join((bond.GetBeginAtom().GetProp("ccd_name"), bond.GetEndAtom().GetProp("ccd_name")))
        torsions[key] = measured
    return torsions


def prepare_ligand(path):
    block = gemmi.cif.read_file(str(path)).sole_block()
    reference = ccd_graph(block)
    stereo_torsions = {}
    try:
        source, smiles, molecule, match = select_smiles(block, reference)
    except ValueError as error:
        try:
            source, smiles, molecule, match, stereo_torsions = kekule_stereo_smiles(block, reference)
        except ValueError:
            raise error from None
    atom_names = [a.GetProp("ccd_name") for a in reference.GetAtoms()]
    smile_to_ccd = [None] * molecule.GetNumAtoms()
    for ccd_index, smile_index in enumerate(match):
        smile_to_ccd[smile_index] = atom_names[ccd_index]

    # Match the installed AF3 graph naming and Boltz-2 SMILES canonical-rank naming.
    counter = Counter()
    af3_names = {}
    for atom, ccd_name in zip(molecule.GetAtoms(), smile_to_ccd, strict=True):
        symbol = atom.GetSymbol().upper()
        counter[symbol] += 1
        af3_names[f"{symbol}{counter[symbol]}"] = ccd_name
    with_hydrogens = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ranks = Chem.CanonicalRankAtoms(with_hydrogens)
    boltz_names = {
        f"{atom.GetSymbol().upper()}{ranks[atom.GetIdx()] + 1}": ccd_name
        for atom, ccd_name in zip(molecule.GetAtoms(), smile_to_ccd, strict=True)
    }
    reverse_index = {smile_index: ccd_index for ccd_index, smile_index in enumerate(match)}
    automorphisms = [
        tuple(reverse_index[permutation[smile_index]] for smile_index in match)
        for permutation in symmetry(molecule)
    ]
    return {
        "ccd": block.name,
        "ccd_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "smiles": smiles,
        "smiles_source": source,
        "rdkit_version": rdBase.rdkitVersion,
        "heavy_atom_count": molecule.GetNumAtoms(),
        "heavy_bond_count": molecule.GetNumBonds(),
        "net_formal_charge": Chem.GetFormalCharge(molecule),
        "stereocenters": {
            atom.GetProp("ccd_name"): atom.GetProp("ccd_stereo")
            for atom in reference.GetAtoms() if atom.GetProp("ccd_stereo") in {"R", "S", "r", "s"}
        },
        "stereobonds": {
            "/".join((bond.GetBeginAtom().GetProp("ccd_name"), bond.GetEndAtom().GetProp("ccd_name"))):
                bond.GetProp("ccd_stereo")
            for bond in reference.GetBonds() if bond.GetProp("ccd_stereo") in {"E", "Z"}
        },
        "aromatic_stereo_validation_torsion_deg": stereo_torsions,
        "atom_names": atom_names,
        "smiles_atom_to_ccd": smile_to_ccd,
        "automorphisms": sorted(automorphisms),
        "af3_atom_names": af3_names,
        "boltz2_atom_names": boltz_names,
    }


def model_ccd_availability(prepared, af3_python, boltz_cache):
    codes = sorted({
        code for entry in prepared["inputs"]
        for chain in entry["chains"] for code in chain if code not in CANONICAL
    })
    af3_probe = """
import json, sys
from alphafold3.constants.chemical_components import Ccd
catalog = Ccd()
print(json.dumps([code for code in json.load(sys.stdin)
                  if code in catalog and catalog[code].get('_chem_comp_atom.atom_id')]))
"""
    available = {"af3": None, "boltz2": None}
    if af3_python:
        af3 = subprocess.run(
            [str(af3_python), "-c", af3_probe],
            input=json.dumps(codes), capture_output=True, text=True, check=True,
        )
        available["af3"] = set(json.loads(af3.stdout))
    if boltz_cache:
        from boltz.data.mol import load_molecules

        boltz = set()
        for code in codes:
            try:
                molecule = load_molecules(str(boltz_cache / "mols"), [code])[code]
                if molecule.GetNumAtoms():
                    boltz.add(code)
            except (FileNotFoundError, KeyError, ValueError):
                continue
        available["boltz2"] = boltz
    return available


def input_payload(entry, ligand, model, available):
    entities = []
    proxies = {}
    used_proxies = set()
    ids = iter(string.ascii_uppercase)
    for chain in entry["chains"]:
        noncanonical = [(i, code) for i, code in enumerate(chain) if code not in CANONICAL]
        absent = [(i + 1, code) for i, code in noncanonical if code not in available]
        if absent:
            raise ValueError(f"installed {model} CCD cannot represent deposited residues {absent}")
        raw = "".join(code if code in CANONICAL else "N" for code in chain)
        key = tuple(chain)
        if model == "boltz2" and key not in proxies:
            # This parser groups on raw sequence before applying CCD overrides.
            if raw in used_proxies:
                position = noncanonical[0][0]
                alternatives = (
                    raw[:position] + letter + raw[position + 1:]
                    for letter in "XBEFHIJKLMOPQRSTVWYZ"
                )
                raw = next((p for p in alternatives if p not in used_proxies), None)
                if raw is None:
                    raise ValueError("Boltz RNA grouping cannot distinguish CCD chain sequences")
            proxies[key] = raw
            used_proxies.add(raw)
        if model == "boltz2":
            chain_data = {
                "id": next(ids), "sequence": proxies[key],
                "modifications": [{"position": i + 1, "ccd": code} for i, code in noncanonical],
            }
        else:
            chain_data = {
                "id": next(ids), "sequence": raw, "unpairedMsa": "",
                "modifications": [
                    {"basePosition": i + 1, "modificationType": code} for i, code in noncanonical
                ],
            }
        entities.append({"rna": chain_data})
    entities.append({"ligand": {"id": next(ids), "smiles": ligand["smiles"]}})
    if model == "af3":
        return {
            "name": entry["id"], "sequences": entities, "modelSeeds": [42],
            "dialect": "alphafold3", "version": 1,
        }
    return {"sequences": entities}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--af3-python", type=Path)
    parser.add_argument("--boltz-cache", type=Path)
    parser.add_argument("--ligands-only", action="store_true")
    args = parser.parse_args()

    ligands, ligand_errors = {}, {}
    for path in sorted((DATA / "ccd").glob("*.cif")):
        try:
            ligand = prepare_ligand(path)
            ligands[path.stem] = ligand
            write_json(DATA / "ligands" / f"{path.stem}.json", ligand)
        except (ValueError, KeyError, RuntimeError) as exc:
            ligand_errors[path.stem] = str(exc)
    print(f"Ligand chemistry: {len(ligands)} ready, {len(ligand_errors)} failed.", flush=True)
    for code, reason in ligand_errors.items():
        print(f"  {code}: {reason}", flush=True)
    if args.ligands_only:
        return

    prepared = json.loads((DATA / "prepared.json").read_text())
    availability = model_ccd_availability(prepared, args.af3_python, args.boltz_cache)
    status = {}
    for entry in prepared["inputs"]:
        state = status.setdefault(entry["id"], {})
        for model, available in availability.items():
            if available is None:
                state[model] = {
                    "state": "unavailable", "reason": f"Not passed a usable {model} installation",
                }
                continue
            is_af3 = model == "af3"
            extension = "json" if is_af3 else "yaml"
            path = DATA / "inputs" / model / f"{entry['id']}.{extension}"
            try:
                code = entry["ligand_ccd"]
                if code not in ligands:
                    raise ValueError(ligand_errors.get(code, f"missing ligand CCD: {code}"))
                payload = input_payload(entry, ligands[code], model, available)
                if is_af3:
                    write_json(path, payload)
                else:
                    write_text(path, yaml.safe_dump(payload, sort_keys=False))
                state[model] = {"state": "ready", "input_file": str(path.relative_to(ROOT))}
            except ValueError as exc:
                state[model] = {"state": "unsupported", "reason": str(exc)}
    write_json(DATA / "model_inputs.json", {
        "inputs": status, "ligand_errors": ligand_errors,
        "supported_modified_ccd": {
            model: sorted(codes) if codes is not None else None
            for model, codes in availability.items()
        },
    })
    for model in availability:
        counts = Counter(row[model]["state"] for row in status.values())
        print(f"{model}: {dict(counts)}")


if __name__ == "__main__":
    main()
