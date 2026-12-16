"""Prepare deposited RNA sequences and model-1 assembly coordinates for scoring."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from gemmi import cif


PILOT_POSES = {"8FZA/C", "8FZA/F", "8QMH/E"}
LIGAND_ALTLOC = {"8QMH/E": "B"}
SOURCE_URL = {
    "mmcif": "https://files.rcsb.org/download/{code}.cif",
    "ccd": "https://files.rcsb.org/ligands/download/{code}.cif",
}
HYDROGEN = {"H", "D", "T"}
MODEL_ID = "1"


def table(block, category, *fields):
    for row in block.find(category + ".", fields):
        yield tuple(cif.as_string(value) for value in row)


def value(block, tag):
    raw = block.find_value(tag)
    return cif.as_string(raw) if raw else ""


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary.write(content)
    temporary_path = Path(temporary.name)
    try:
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def cache_file(cache, kind, code):
    path = cache / kind / f"{code}.cif"
    url = SOURCE_URL[kind].format(code=code)
    if path.is_file():
        return path, url

    error = None
    for _ in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                raw = response.read()
            if not raw.lstrip().startswith(b"data_"):
                raise ValueError("response does not contain an mmCIF data block")
            atomic_write(path, raw)
            return path, url
        except (OSError, ValueError) as exc:
            error = exc
    raise RuntimeError(f"{url}: {error}")


def open_source(root, file_info, kind, code):
    path, url = file_info
    raw = path.read_bytes()
    document = cif.read_string(raw.decode("utf-8"))
    block = document.sole_block()
    tag = "_entry.id" if kind == "mmcif" else "_chem_comp.id"
    if block.name.upper() != code or value(block, tag).upper() != code:
        raise ValueError(f"{path}: expected CIF identifier {code}, found {block.name}")
    source = {
        "path": path.relative_to(root).as_posix(),
        "url": url,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "bytes": len(raw),
    }
    if kind == "mmcif":
        history = [
            (int(ordinal), major, minor, date)
            for ordinal, content_type, major, minor, date in table(
                block, "_pdbx_audit_revision_history",
                "ordinal", "data_content_type", "major_revision", "minor_revision", "revision_date",
            )
            if content_type == "Structure model"
        ]
        if history:
            _, major, minor, date = max(history)
            source.update(version=f"{major}.{minor}", revision_date=date)
        else:
            source.update(version=None, revision_date=None)
    else:
        date = value(block, "_chem_comp.pdbx_modified_date")
        source.update(
            version=date or None,
            revision_date=date or None,
            initial_date=value(block, "_chem_comp.pdbx_initial_date") or None,
            release_status=value(block, "_chem_comp.pdbx_release_status") or None,
        )
    return block, source


def operator_choices(expression):
    """Return operator tuples in mmCIF application order (apply right to left)."""
    expression = re.sub(r"\s", "", expression)
    if expression.startswith("("):
        groups = re.findall(r"\(([^()]*)\)", expression)
        if "".join(f"({group})" for group in groups) != expression:
            raise ValueError(f"invalid operator expression {expression!r}")
    else:
        groups = [expression]

    choices = []
    for group in groups:
        group_choices = []
        for token in group.split(","):
            span = re.fullmatch(r"(\d+)-(\d+)", token)
            if span:
                start, stop = (int(item) for item in span.groups())
                if stop < start:
                    raise ValueError(f"invalid operator range {token!r}")
                group_choices.extend(str(number) for number in range(start, stop + 1))
            elif token and "(" not in token and ")" not in token:
                group_choices.append(token)
            else:
                raise ValueError(f"invalid operator expression {expression!r}")
        choices.append(group_choices)
    return set(itertools.product(*choices))


def assembly_data(block):
    membership = defaultdict(set)
    for assembly_id, expression, asym_ids in table(
        block, "_pdbx_struct_assembly_gen", "assembly_id", "oper_expression", "asym_id_list",
    ):
        operators = operator_choices(expression)
        for asym_id in asym_ids.split(","):
            membership[assembly_id, asym_id.strip()].update(operators)

    matrix_fields = [
        field
        for row in range(1, 4)
        for field in [*(f"matrix[{row}][{col}]" for col in range(1, 4)), f"vector[{row}]"]
    ]
    matrices = {}
    for operator, *items in table(block, "_pdbx_struct_oper_list", "id", *matrix_fields):
        coefficients = tuple(float(item) for item in items)
        matrices[operator] = tuple(coefficients[i:i + 4] for i in range(0, 12, 4))
    return membership, matrices


def apply_operator(position, matrix):
    x, y, z = position
    return [a * x + b * y + c * z + shift for a, b, c, shift in matrix]


def deposited_rna(block):
    asym_to_entity = dict(table(block, "_struct_asym", "id", "entity_id"))
    entities = {
        entity for entity, polymer in table(block, "_entity_poly", "entity_id", "type")
        if polymer == "polyribonucleotide"
    }
    by_position = defaultdict(lambda: defaultdict(set))
    for entity, number, monomer in table(block, "_entity_poly_seq", "entity_id", "num", "mon_id"):
        if entity in entities:
            by_position[entity][int(number)].add(monomer)
    return {
        asym: by_position[entity] for asym, entity in asym_to_entity.items()
        if entity in by_position
    }


def full_sequence(deposited, asym):
    if asym not in deposited:
        raise ValueError(f"label_asym_id {asym!r} has no deposited RNA sequence")
    positions = deposited[asym]
    if sorted(positions) != list(range(1, len(positions) + 1)):
        raise ValueError(f"label_asym_id {asym!r} has noncontiguous entity_poly_seq numbers")
    sequence = []
    for number in sorted(positions):
        monomers = positions[number]
        if len(monomers) != 1:
            raise ValueError(f"label_asym_id {asym!r}, position {number}: deposited monomers {sorted(monomers)}")
        sequence.append(next(iter(monomers)))
    return sequence


def model_atoms(block, chain_ids):
    atoms = defaultdict(lambda: defaultdict(list))
    for raw in block.find("_atom_site.", (
        "label_asym_id", "pdbx_PDB_model_num", "type_symbol", "label_seq_id",
        "label_comp_id", "label_atom_id", "label_alt_id", "occupancy", "Cartn_x", "Cartn_y", "Cartn_z",
    )):
        asym, model, element = raw[0], raw[1], raw[2]
        if model != MODEL_ID or asym not in chain_ids or element.upper() in HYDROGEN:
            continue
        sequence_id, monomer, name, alt, occupancy, *xyz = (
            cif.as_string(raw[column]) for column in range(3, len(raw))
        )
        occupancy = float(occupancy) if occupancy else 1.0
        if occupancy > 0.0:
            atoms[asym][sequence_id].append((monomer, name, alt, occupancy, tuple(map(float, xyz))))
    return atoms


def select_coordinates(atoms, matrix, altloc):
    choices = {}
    for _, name, alt, _, position in atoms:
        if alt and alt != altloc:
            continue
        if name in choices:
            previous = choices[name][0]
            if previous == alt:
                raise ValueError(f"duplicate atom name {name!r} for conformer {alt or 'shared'}")
            if not alt:
                continue
        choices[name] = (alt, apply_operator(position, matrix))
    return {name: xyz for name, (_, xyz) in choices.items()}


def rna_coordinates(atoms, sequence, matrix):
    result = {}
    for number, records in atoms.items():
        position = int(number)
        if position < 1 or position > len(sequence):
            raise ValueError(f"RNA coordinate sequence position {number!r} is outside entity_poly_seq")
        observed = {monomer for monomer, _, _, _, _ in records}
        if observed != {sequence[position - 1]}:
            raise ValueError(f"RNA position {position}: coordinate monomers {sorted(observed)} disagree with deposited sequence")
        occupancies = defaultdict(list)
        for _, _, alt, occupancy, _ in records:
            if alt:
                occupancies[alt].append(occupancy)
        altloc = min(occupancies, key=lambda alt: (-mean(occupancies[alt]), -len(occupancies[alt]), alt)) if occupancies else ""
        result[number] = select_coordinates(records, matrix, altloc)
    return result


def reference(row, copies, chains, membership, matrices, atoms, heavy_atoms):
    pose_id, assembly_id, ligand_ccd = row["pose_id"], row["assembly_id"], row["ligand_ccd"]
    pdb_id, ligand_asym = pose_id.split("/")
    for asym, operator in [*copies, (ligand_asym, "1")]:
        if (operator,) not in membership[assembly_id, asym] or operator not in matrices:
            raise ValueError(f"{asym}@{operator} is not generated in assembly {assembly_id}")

    ligand_groups = atoms[ligand_asym]
    if len(ligand_groups) != 1:
        raise ValueError(f"model {MODEL_ID} ligand {ligand_asym} has {len(ligand_groups)} coordinate groups")
    ligand_atoms = next(iter(ligand_groups.values()))
    observed_ccds = {monomer for monomer, _, _, _, _ in ligand_atoms}
    if observed_ccds != {ligand_ccd}:
        raise ValueError(f"ligand CCD mismatch: manifest {ligand_ccd}, mmCIF {sorted(observed_ccds)}")

    altloc = LIGAND_ALTLOC.get(pose_id, "")
    observed_alts = {alt for _, _, alt, _, _ in ligand_atoms if alt}
    if (altloc and altloc not in observed_alts) or (not altloc and observed_alts):
        raise ValueError(f"ligand conformer {altloc!r} disagrees with observed alternatives {sorted(observed_alts)}")
    ligand = select_coordinates(ligand_atoms, matrices["1"], altloc)
    extra = set(ligand) - heavy_atoms
    if extra:
        raise ValueError(f"ligand coordinate names not in CCD: {sorted(extra)}")

    return {
        "pdb_id": pdb_id,
        "assembly_id": assembly_id,
        "model_id": MODEL_ID,
        "ligand_asym_id": ligand_asym,
        "ligand_operator_id": "1",
        "ligand_altloc": altloc or None,
        "ligand_ccd": ligand_ccd,
        "ligand": ligand,
        "ligand_missing_heavy_atoms": sorted(heavy_atoms - ligand.keys()),
        "chains": [
            {
                "asym_id": asym,
                "operator_id": operator,
                "sequence": chain,
                "residues": rna_coordinates(atoms[asym], chain, matrices[operator]),
            }
            for (asym, operator), chain in zip(copies, chains, strict=True)
        ],
    }


def prepare(root, pilot=False, jobs=8):
    data = root / "data"
    cache = data / "rl_benchmark"
    ids = {entry.upper() for entry in json.loads((data / "rl_pdb_id.json").read_text())}
    with (data / "rl_pose_manifest.csv").open(newline="") as manifest:
        rows = list(csv.DictReader(manifest))
    if len({row["pose_id"] for row in rows}) != len(rows):
        raise ValueError("pose manifest has duplicate pose identifiers")
    manifest_ids = {row["pose_id"].split("/")[0] for row in rows}
    id_check = {
        "missing_from_manifest": sorted(ids - manifest_ids),
        "missing_from_id_list": sorted(manifest_ids - ids),
        "pdb_count_id_list": len(ids),
        "pdb_count_manifest": len(manifest_ids),
    }
    grouped = defaultdict(list)
    failures = {}
    for row in rows:
        pose = row["pose_id"]
        pdb, _ = pose.split("/")
        if pilot and pose not in PILOT_POSES:
            continue
        if pdb in ids:
            grouped[pdb].append(row)
        else:
            failures[pose] = f"{pdb} is missing from the original PDB ID list"

    ccd_ids = sorted({row["ligand_ccd"] for group in grouped.values() for row in group})
    requests = [("mmcif", pdb) for pdb in grouped] + [("ccd", ccd) for ccd in ccd_ids]

    def download(request):
        try:
            return cache_file(cache, *request), None
        except (OSError, RuntimeError, ValueError) as exc:
            return None, str(exc)

    with ThreadPoolExecutor(max_workers=jobs) as executor:
        fetched = dict(zip(requests, executor.map(download, requests), strict=True))

    sources = {"mmcif": {}, "ccd": {}}
    source_failures = {"mmcif": {}, "ccd": {}}

    def read(kind, code):
        path, error = fetched[kind, code]
        if error:
            source_failures[kind][code] = error
            return None
        try:
            block, source = open_source(root, path, kind, code)
        except (OSError, RuntimeError, ValueError) as exc:
            source_failures[kind][code] = str(exc)
            return None
        sources[kind][code] = source
        return block

    ligand_atoms = {}
    for ccd in ccd_ids:
        block = read("ccd", ccd)
        if block is not None:
            names = {
                name for name, element in table(block, "_chem_comp_atom", "atom_id", "type_symbol")
                if element.upper() not in HYDROGEN
            }
            if names:
                ligand_atoms[ccd] = names
            else:
                source_failures["ccd"][ccd] = "CCD contains no heavy atoms"

    inputs = {}
    references = {}
    for pdb, group in grouped.items():
        block = read("mmcif", pdb)
        if block is None:
            failures.update({row["pose_id"]: source_failures["mmcif"][pdb] for row in group})
            continue
        chain_copies = {
            row["pose_id"]: [tuple(copy.split("@")) for copy in row["rna_copies"].split("|")]
            for row in group
        }
        chain_ids = {
            asym for copies in chain_copies.values() for asym, _ in copies
        } | {row["pose_id"].split("/")[1] for row in group}
        try:
            deposited = deposited_rna(block)
        except (ValueError, KeyError) as exc:
            failures.update({row["pose_id"]: f"deposited RNA sequence: {exc}" for row in group})
            continue
        coordinate_error = None
        try:
            membership, matrices = assembly_data(block)
            atoms = model_atoms(block, chain_ids)
        except (ValueError, KeyError) as exc:
            coordinate_error = f"model {MODEL_ID} assembly coordinates: {exc}"
        for row in group:
            pose_id, ligand_ccd = row["pose_id"], row["ligand_ccd"]
            copies = chain_copies[pose_id]
            try:
                chains = [full_sequence(deposited, asym) for asym, _ in copies]
                key = tuple(sorted(map(tuple, chains))), ligand_ccd
            except (ValueError, KeyError) as exc:
                failures[pose_id] = str(exc)
                continue
            item = inputs.setdefault(key, {
                "id": pose_id.replace("/", "_"),
                "ligand_ccd": ligand_ccd,
                "chains": [list(chain) for chain in key[0]],
                "poses": [],
            })
            item["poses"].append(pose_id)
            if coordinate_error:
                failures[pose_id] = coordinate_error
                continue
            if ligand_ccd not in ligand_atoms:
                failures[pose_id] = source_failures["ccd"][ligand_ccd]
                continue
            try:
                pose = reference(row, copies, chains, membership, matrices, atoms, ligand_atoms[ligand_ccd])
            except (ValueError, KeyError) as exc:
                failures[pose_id] = str(exc)
                continue
            references[pose_id] = {"input_id": item["id"], **pose}

    groups = defaultdict(list)
    for item in inputs.values():
        groups[len(item["poses"])].append(item["poses"])
    result = {
        "inputs": list(inputs.values()),
        "references": references,
        "pose_failures": failures,
        "id_check": id_check,
        "sources": sources,
        "source_failures": source_failures,
        "counts": {
            "pdb_entries": len(sources["mmcif"]),
            "pdb_entries_requested": len(grouped),
            "pose_rows": sum(len(group) for group in grouped.values()),
            "references": len(references),
            "unique_inputs": len(inputs),
            "ligand_ccds": len(ccd_ids),
            "inputs_by_pose_count": {str(count): len(group) for count, group in sorted(groups.items())},
            "shared_reference_groups": [poses for count, group in groups.items() if count > 1 for poses in group],
        },
    }
    atomic_write(cache / "prepared.json", (json.dumps(result, ensure_ascii=False) + "\n").encode("utf-8"))
    print(json.dumps(result["counts"], ensure_ascii=False), flush=True)
    if failures or any(source_failures.values()) or ids != manifest_ids:
        print(json.dumps({
            "id_check": id_check, "pose_failures": failures, "source_failures": source_failures,
        }, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--jobs", type=int, default=8, help="maximum concurrent RCSB downloads")
    parser.add_argument("--pilot", action="store_true", help="prepare the three included pilot reference poses")
    args = parser.parse_args()
    prepare(args.root.resolve(), args.pilot, args.jobs)


if __name__ == "__main__":
    main()
