"""Build RNA-only AF3 MSAs from the three installed nucleotide databases."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import monotonic


ROOT = Path(__file__).resolve().parents[1]
DATABASES = {
    "rfam_rna": "rfam_14_9_clust_seq_id_90_cov_80_rep_seq.fasta",
    "rna_central_rna": "rnacentral_active_seq_id_90_cov_80_linclust.fasta",
    "nt_rna": "nt_rna_2023_02_23_clust_seq_id_90_cov_80_rep_seq.fasta",
}
DATABASE_RELEASE_URL = "https://storage.googleapis.com/alphafold-databases/v3.0"
E_VALUE = 1e-3
MAX_SEQUENCES = 10_000
SCHEMA_VERSION = 1
RNA_ALPHABET = frozenset("ACGUTNRYSWKMBDHVX")


def digest(data):
    return sha256(data).hexdigest()


def atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stream.write(text)
        temporary = Path(stream.name)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, json.dumps(value, indent=2) + "\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_a3m(query, text):
    """Validate the exact first row and count distinct aligned non-query rows."""
    rows = []
    current = None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current is not None:
                rows.append("".join(current))
            current = []
        elif current is None:
            raise ValueError("A3M sequence precedes its first FASTA header")
        else:
            current.append(line)
    if current is not None:
        rows.append("".join(current))
    if not rows or rows[0] != query:
        raise ValueError("A3M first row does not match its exact RNA query")
    distinct = {query.replace("T", "U")}
    for row in rows[1:]:
        if set(row.upper()) - RNA_ALPHABET - {"-"}:
            raise ValueError("A3M contains a non-nucleotide alignment character")
        aligned = "".join(base for base in row if not base.islower()).replace("T", "U")
        if len(aligned) != len(query) or not any(base in "ACGU" for base in aligned):
            raise ValueError("A3M has a homolog row without aligned nucleotide evidence")
        distinct.add(aligned)
    return len(rows), len(distinct) - 1


def discover_databases(directory):
    discovered = {}
    for name, filename in DATABASES.items():
        path = (directory / filename).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"RNA MSA database {name} is missing: {path}")
        stats = path.stat()
        with path.open("rb") as raw:
            if not raw.readline().startswith(b">"):
                raise ValueError(f"Not a FASTA sequence database: {path}")
        compressed = path.with_suffix(path.suffix + ".zst")
        discovered[name] = {
            "path": str(path),
            "bytes": stats.st_size,
            "mtime_ns": stats.st_mtime_ns,
            "archive_path": str(compressed) if compressed.is_file() else None,
            "archive_bytes": compressed.stat().st_size if compressed.is_file() else None,
        }
    return discovered


def discover_tools():
    tools = {}
    for name in ("nhmmer", "hmmalign", "hmmbuild"):
        binary = shutil.which(name, path=str(Path(sys.executable).parent)) or shutil.which(name)
        if binary is None:
            raise FileNotFoundError(f"Cannot find {name} in the installed AF3 environment or PATH")
        binary = str(Path(binary).resolve())
        help_output = subprocess.run([binary, "-h"], check=True, capture_output=True, text=True)
        tools[name] = {
            "path": binary,
            "version": next(line[2:] for line in help_output.stdout.splitlines() if line.startswith("# HMMER")),
            "sha256": digest(Path(binary).read_bytes()),
        }
    return tools


def native_configs(settings, databases):
    from alphafold3.constants import mmcif_names
    from alphafold3.data import msa_config

    tools = settings["tools"]
    return {
        name: msa_config.RunConfig(
            config=msa_config.NhmmerConfig(
                binary_path=tools["nhmmer"]["path"],
                hmmalign_binary_path=tools["hmmalign"]["path"],
                hmmbuild_binary_path=tools["hmmbuild"]["path"],
                database_config=msa_config.DatabaseConfig(name=name, path=info["path"]),
                n_cpu=settings["nhmmer_cpus"],
                e_value=E_VALUE,
                alphabet="rna",
                z_value=None,
                max_sequences=MAX_SEQUENCES,
                max_parallel_shards=None,
            ),
            chain_poly_type=mmcif_names.RNA_CHAIN,
            crop_size=None,
        )
        for name, info in databases.items()
    }


def cached_alignment(query, directory, name, fingerprint):
    info_path = directory / f"{name}.json"
    a3m_path = directory / f"{name}.a3m"
    try:
        info = read_json(info_path)
        if info["state"] != "ready" or info["fingerprint"] != fingerprint:
            return None
        text = a3m_path.read_text(encoding="utf-8")
        depth, homologs = verify_a3m(query, text)
        if (depth, homologs) != (info["depth"], info["homolog_count"]):
            return None
        if digest(text.encode()) != info["a3m_sha256"]:
            return None
    except (OSError, ValueError, KeyError):
        return None
    return info, text


def cache_result(query, directory, name, root, fingerprint, text, elapsed):
    path = directory / f"{name}.a3m"
    depth, homologs = verify_a3m(query, text)
    info = {
        "state": "ready",
        "fingerprint": fingerprint,
        "a3m_path": str(path.relative_to(root)),
        "a3m_sha256": digest(text.encode()),
        "depth": depth,
        "homolog_count": homologs,
        "elapsed_seconds": round(elapsed, 3),
    }
    atomic_write(path, text)
    write_json(directory / f"{name}.json", info)
    return info, text


def search_database(query, directory, name, root, fingerprint, config):
    from alphafold3.data import msa

    if cached := cached_alignment(query, directory, name, fingerprint):
        return cached
    started = monotonic()
    logging.info("query %s database %s starting", directory.name, name)
    try:
        alignment = msa.get_msa(
            target_sequence=query,
            run_config=config,
            chain_poly_type=config.chain_poly_type,
        )
        record = cache_result(query, directory, name, root, fingerprint, alignment.to_a3m(), monotonic() - started)
        logging.info("query %s database %s depth %d in %.2fs", directory.name, name, record[0]["depth"], monotonic() - started)
        return record
    except Exception as error:
        reason = f"{type(error).__name__}: {error}"
        failure = {"state": "failed", "reason": reason, "elapsed_seconds": round(monotonic() - started, 3)}
        write_json(directory / f"{name}.json", failure)
        logging.error("query %s database %s failed: %s", directory.name, name, reason)
        return failure, None


def matching_query(query, directory, names, fingerprint):
    merged = cached_alignment(query, directory, "merged", fingerprint)
    databases = {
        name: cached_alignment(query, directory, name, fingerprint)
        for name in names
    }
    if merged is None or any(record is None for record in databases.values()):
        return None
    return {
        "sequence": query,
        **merged[0],
        "databases": {name: record[0] for name, record in databases.items()},
    }


def prepare_query(query, directory, root, fingerprint, configs):
    from alphafold3.data import msa

    started = monotonic()
    with ThreadPoolExecutor(max_workers=len(configs)) as workers:
        pending = {
            workers.submit(search_database, query, directory, name, root, fingerprint, config): name
            for name, config in configs.items()
        }
        results = {pending[future]: future.result() for future in as_completed(pending)}
    provenance = {name: results[name][0] for name in configs}
    failed = [f"{name}: {info['reason']}" for name, info in provenance.items() if info["state"] == "failed"]
    if failed:
        return {"state": "failed", "sequence": query, "databases": provenance, "reason": "; ".join(failed)}
    try:
        merged = msa.Msa.from_multiple_msas(
            msas=[
                msa.Msa.from_a3m(
                    query_sequence=query,
                    chain_poly_type=config.chain_poly_type,
                    a3m=results[name][1],
                    deduplicate=False,
                )
                for name, config in configs.items()
            ],
            deduplicate=True,
        ).to_a3m()
        info, _ = cache_result(query, directory, "merged", root, fingerprint, merged, monotonic() - started)
        return {"sequence": query, **info, "databases": provenance}
    except (RuntimeError, ValueError) as exc:
        reason = f"Cannot merge RNA MSAs: {exc}"
        logging.error("query %s %s", directory.name, reason)
        return {"state": "failed", "sequence": query, "databases": provenance, "reason": reason}


def input_sequences(payload):
    return [entity["rna"] for entity in payload["sequences"] if "rna" in entity]


def rna_query(chain):
    """Derive the alignment query AF3 expects without altering the input RNA."""
    from alphafold3.common.folding_input import RnaChain
    from alphafold3.constants import residue_names

    native = RnaChain.from_dict({"rna": chain})
    # AF3 maps the polymer CCD to letters and then filters the nucleic alphabet
    # in MSA.compute_features. The JSON's N can be a placeholder for a CCD.
    allowed = residue_names.DNA_TYPES_ONE_LETTER + residue_names.RNA_TYPES_ONE_LETTER_WITH_UNKNOWN
    return "".join(base if base in allowed else residue_names.UNK_NUCLEIC_ONE_LETTER for base in native.sequence)


def input_record(root, output, input_id, base, expected_queries, query_status):
    chains = []
    for chain, query in zip(input_sequences(base), expected_queries, strict=True):
        key = digest(query.encode())
        status = query_status[key]
        chains.append({
            "id": chain["id"],
            "query_sequence": query,
            "query_sha256": key,
            "query_state": status["state"],
            "depth": status.get("depth"),
            "homolog_count": status.get("homolog_count"),
            "a3m_path": status.get("a3m_path"),
            "error": status.get("reason"),
        })
    failures = [f"{chain['id']}: {chain['error']}" for chain in chains if chain["query_state"] == "failed"]
    ready_count = sum(chain["query_state"] == "ready" for chain in chains)
    state = "failed" if failures else "ready" if ready_count == len(chains) else "pending"
    return {
        "state": state,
        "input_file": str((output / "msa_inputs" / f"{input_id}.json").relative_to(root)) if state == "ready" else None,
        "chains": chains,
        "searched_chains": ready_count,
        "has_homologs": any((chain["homolog_count"] or 0) > 0 for chain in chains),
        "reason": "; ".join(failures) if failures else None,
    }


def publish(root, output, config, raw_inputs, expected_queries, queries):
    records = {}
    for input_id, base in raw_inputs.items():
        record = input_record(root, output, input_id, base, expected_queries[input_id], queries)
        if record["state"] == "ready":
            payload = json.loads(json.dumps(base))
            for chain, item in zip(input_sequences(payload), record["chains"], strict=True):
                chain["unpairedMsa"] = (root / item["a3m_path"]).read_text(encoding="utf-8")
            write_json(root / record["input_file"], payload)
        records[input_id] = record
    write_json(output / "msa_manifest.json", {**config, "inputs": records, "queries": queries})


def prepare(root, database_directory, selected, n_cpu, query_jobs):
    from absl import logging as absl_logging

    baseline = root / "data" / "rl_benchmark" / "inputs" / "af3"
    output = root / "data" / "rl_benchmark_msa"
    logs = root / "results" / "rl_benchmark_msa" / "msa_prepare"
    logs.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    log = logs / f"{run_stamp}-{os.getpid()}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log, encoding="utf-8")],
    )
    absl_logging.set_verbosity(absl_logging.INFO)
    command = [sys.executable, *sys.argv]
    logging.info("MSA preparation: %s", shlex.join(command))
    logging.info("MSA preparation log: %s", log)
    logging.info("Concurrent exact RNA queries: %d, Nhmmer CPU threads per database: %d", query_jobs, n_cpu)
    databases = discover_databases(database_directory)
    settings = {
        "af3_version": version("alphafold3"),
        "nhmmer_cpus": n_cpu,
        "tools": discover_tools(),
        "e_value": E_VALUE,
        "max_sequences_per_database": MAX_SEQUENCES,
        "alphabet": "rna",
        "sharded": False,
        "merge_order": list(DATABASES),
        "deduplicate": True,
        "templates": False,
    }
    fingerprint = digest(json.dumps([SCHEMA_VERSION, databases, settings], sort_keys=True).encode())
    config = {
        "schema_version": SCHEMA_VERSION,
        "databases": {
            name: {
                **info,
                "archive_source_url": f"{DATABASE_RELEASE_URL}/{DATABASES[name]}.zst",
            }
            for name, info in databases.items()
        },
        "settings": settings,
        "fingerprint": fingerprint,
        "command": command,
        "log": str(log.relative_to(root)),
        "query_jobs": query_jobs,
        "query_source": "AF3 RnaChain CCD-to-letter mapping and MSA nucleic alphabet filter",
    }
    configs = native_configs(settings, databases)
    inputs = {path.stem: read_json(path) for path in sorted(baseline.glob("*.json"))}
    if not inputs:
        raise ValueError(f"No baseline AF3 inputs found in {baseline}")
    for input_id, payload in inputs.items():
        chains = input_sequences(payload)
        if not chains or any(chain.get("unpairedMsa") != "" for chain in chains):
            raise ValueError(f"{input_id}: baseline JSON must contain RNA chains with empty MSAs")
    if any(input_id not in inputs for input_id in selected):
        raise ValueError(f"Unknown baseline AF3 inputs: {sorted(set(selected) - inputs.keys())}")

    expected_queries = {
        input_id: [rna_query(chain) for chain in input_sequences(payload)]
        for input_id, payload in inputs.items()
    }
    all_queries = dict.fromkeys(query for queries in expected_queries.values() for query in queries)
    queries = {}
    alignment_directory = output / "alignments" / fingerprint[:16]
    for query in all_queries:
        key = digest(query.encode())
        cached = matching_query(query, alignment_directory / key, configs, fingerprint)
        queries[key] = cached or {"state": "pending", "sequence": query}
    publish(root, output, config, inputs, expected_queries, queries)

    desired_queries = dict.fromkeys(
        query for input_id in (selected or list(inputs)) for query in expected_queries[input_id]
    )
    pending_queries = {
        digest(query.encode()): query for query in desired_queries
        if queries[digest(query.encode())]["state"] != "ready"
    }
    with ThreadPoolExecutor(max_workers=query_jobs) as workers:
        futures = {
            workers.submit(prepare_query, query, alignment_directory / key, root, fingerprint, configs): key
            for key, query in pending_queries.items()
        }
        for future in as_completed(futures):
            key = futures[future]
            queries[key] = future.result()
            publish(root, output, config, inputs, expected_queries, queries)
            status = queries[key]
            logging.info("query %s length %d state=%s depth=%s", key, len(status["sequence"]), status["state"], status.get("depth"))
    failed = sum(queries[digest(query.encode())]["state"] == "failed" for query in desired_queries)
    logging.info("Selected distinct queries: %d, failed: %d", len(desired_queries), failed)
    return int(bool(failed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--db-dir", type=Path, default=os.environ.get("RNA_DB_DIR"), required=not os.environ.get("RNA_DB_DIR"))
    parser.add_argument("--ids", nargs="+", default=[], help="input IDs; omit to search all eligible inputs")
    parser.add_argument("--nhmmer-cpus", type=int, default=2, help="worker CPUs per database search")
    parser.add_argument("--query-jobs", type=int, default=1, help="maximum concurrent exact RNA queries")
    args = parser.parse_args()
    if args.nhmmer_cpus < 1 or args.query_jobs < 1:
        parser.error("--nhmmer-cpus and --query-jobs must be positive")
    root = args.root.resolve()
    output = root / "data" / "rl_benchmark_msa"
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, f"Another MSA preparation process owns {output}\n")
        try:
            return prepare(root, args.db_dir, args.ids, args.nhmmer_cpus, args.query_jobs)
        except (FileNotFoundError, ValueError) as exc:
            parser.exit(2, f"MSA preparation could not start: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
