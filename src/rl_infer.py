#!/usr/bin/env python3
"""Run and resume the installed AF3 and Boltz-2 structure predictors."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/rl_benchmark"
RESULTS = ROOT / "results/rl_benchmark"
MODELS = ("af3", "boltz2")
SEED, SAMPLE_COUNT = 42, 5
OOM = re.compile(
    r"out of memory|resource_exhausted|failed to allocate|cuda_error_out_of_memory|"
    r"cudnn_status_alloc_failed|memoryerror|oom-kill", re.I
)

# Import the installed native parsers in their respective model interpreters.
PREFLIGHT = r"""
import json
from pathlib import Path
import sys

model, cache = sys.argv[1:]
if model == "af3":
    from alphafold3.common.folding_input import Ligand, RnaChain, load_fold_inputs_from_path
    from alphafold3.constants.chemical_components import Ccd
    ccd = Ccd()
else:
    import yaml
    from boltz.data import const
    from boltz.data.mol import load_canonicals
    from boltz.data.parse.yaml import parse_yaml
    from rdkit import Chem
    Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)
    mol_dir = Path(cache) / "mols"
    ccd = load_canonicals(mol_dir)
results = {}
for request in json.load(sys.stdin):
    path = Path(request["file"])
    try:
        if model == "af3":
            inp, = load_fold_inputs_from_path(path)
            if list(inp.rng_seeds) != [42] or inp.bonded_atom_pairs:
                raise ValueError("AF3 requires seed 42 and no user-specified bonds")
            rna = [chain for chain in inp.chains if isinstance(chain, RnaChain)]
            ligands = [chain for chain in inp.chains if isinstance(chain, Ligand)]
            if len(ligands) != 1 or not ligands[0].smiles or len(rna) + 1 != len(inp.chains):
                raise ValueError("AF3 requires RNA chains and one SMILES ligand")
            if any(chain.unpaired_msa != "" for chain in rna):
                raise ValueError("AF3 RNA unpairedMsa must be explicitly empty")
            actual = [list(chain.to_ccd_sequence()) for chain in rna]
            dictionary = Ccd(user_ccd=inp.user_ccd) if inp.user_ccd else ccd
            missing = sorted({code for chain in actual for code in chain if code not in dictionary})
            if missing:
                raise ValueError("AF3 CCD components missing: " + ", ".join(missing))
            inp.to_structure(dictionary)
        else:
            raw = yaml.safe_load(path.read_text())
            if any(raw.get(key) for key in ("templates", "constraints", "properties")):
                raise ValueError("Boltz-2 templates, restraints and affinity properties must be empty")
            items = raw["sequences"]
            rna = [item["rna"] for item in items if "rna" in item]
            ligands = [item["ligand"] for item in items if "ligand" in item]
            if len(ligands) != 1 or not ligands[0].get("smiles") or len(rna) + 1 != len(items):
                raise ValueError("Boltz-2 requires RNA chains and one SMILES ligand")
            expected_ids = [
                chain_id for item in rna
                for chain_id in ([item["id"]] if isinstance(item["id"], str) else item["id"])
            ]
            target = parse_yaml(path, ccd, mol_dir, boltz2=True)
            if any(chain.msa_id != -1 for chain in target.record.chains):
                raise ValueError("Boltz-2 loaded a non-query MSA")
            actual_by_id = {}
            for chain in target.structure.chains:
                if chain["mol_type"] == const.chain_type_ids["RNA"]:
                    start = int(chain["res_idx"])
                    end = start + int(chain["res_num"])
                    actual_by_id[str(chain["name"])] = target.structure.residues["name"][start:end].tolist()
            actual = [actual_by_id[chain_id] for chain_id in expected_ids]
        expected = request["chains"]
        if actual != expected:
            if len(actual) != len(expected):
                raise ValueError(f"native parser saw {len(actual)} RNA chains, expected {len(expected)}")
            differences = []
            for index, (observed, wanted) in enumerate(zip(actual, expected), 1):
                if len(observed) != len(wanted):
                    differences.append(f"chain {index}: {len(observed)} residues instead of {len(wanted)}")
                differences.extend(
                    f"chain {index} residue {position}: {got} instead of {want}"
                    for position, (got, want) in enumerate(zip(observed, wanted), 1)
                    if got != want
                )
            raise ValueError("native parser changed CCD sequence: " + "; ".join(differences[:12]))
        results[request["id"]] = None
    except Exception as exc:
        results[request["id"]] = f"{type(exc).__name__}: {exc}"
print("RL_PREFLIGHT=" + json.dumps(results))
"""


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def hash_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path, root=ROOT):
    return str(path.relative_to(root) if path.is_relative_to(root) else path)


def write_json(path, payload):
    path.parent.mkdir(exist_ok=True, parents=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def read_json(path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def configured_path(argument, name):
    value = argument or os.environ.get(name)
    if not value:
        raise ValueError(f"Missing {name}. See docs/sampling.md")
    return Path(value).expanduser().absolute()


def model_python(argument, name, package):
    python = present(configured_path(argument, name), name)
    result = subprocess.run(
        [str(python), "-c", "import importlib.metadata as m,sys; print(m.version(sys.argv[1]))", package],
        capture_output=True, text=True,
    )
    if result.returncode:
        raise ValueError(f"{name} cannot locate the {package} package")
    return python, result.stdout.strip()


def present(path, label):
    if path is None or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"{label} unavailable: {path}")
    return path.absolute()


def gpu_inventory():
    command = shutil.which("nvidia-smi")
    if not command:
        return []
    keys = ["memory.total", "memory.free"]
    result = subprocess.run(
        [command, "--query-gpu=" + ",".join(keys), "--format=csv,noheader,nounits"],
        capture_output=True, text=True,
    )
    return [dict(zip(keys, row)) for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True)]


def discover(args):
    models = {}
    try:
        python, version = model_python(args.af3_python, "AF3_PYTHON", "alphafold3")
        models["af3"] = {"python": str(python), "version": version}
        runner = present(configured_path(args.af3_runner, "AF3_RUNNER"), "AF3 runner")
        model_dir = configured_path(args.af3_model_dir, "AF3_MODEL_DIR")
        checkpoint_candidates = [model_dir / name for name in ("af3.bin.zst", "af3.bin")]
        checkpoint = present(next((path for path in checkpoint_candidates if path.is_file()), None), "AF3 weights")
        models["af3"].update(runner=str(runner), checkpoint=str(checkpoint))
    except ValueError as exc:
        models.setdefault("af3", {})["error"] = str(exc)
    try:
        python, version = model_python(args.boltz_python, "BOLTZ_PYTHON", "boltz")
        models["boltz2"] = {"python": str(python), "version": version}
        executable = present(python.parent / "boltz", "Boltz command")
        caches = [configured_path(args.boltz_cache, "BOLTZ_CACHE")]
        cache = next((
            path.absolute() for path in caches if (path / "mols").is_dir()
            and all((path / name).is_file() for name in ("boltz2_conf.ckpt", "boltz2_aff.ckpt", "mols.tar"))
        ), None)
        if cache is None:
            raise ValueError("No populated Boltz-2 cache with structure weights, local CCD and CLI-required affinity weights")
        checkpoint = present(cache / "boltz2_conf.ckpt", "Boltz-2 structure checkpoint")
        models["boltz2"].update(executable=str(executable), cache=str(cache), checkpoint=str(checkpoint))
    except ValueError as exc:
        models.setdefault("boltz2", {})["error"] = str(exc)
    return {"models": models, "gpu": gpu_inventory()}


def cif_has_atoms(path):
    try:
        content = path.read_text()
    except (OSError, UnicodeError):
        return False
    return (
        re.search(r"^data_\S+", content, re.MULTILINE) is not None
        and all(f"_atom_site.Cartn_{axis}" in content for axis in "xyz")
        and re.search(r"^(?:ATOM|HETATM)\s+", content, re.MULTILINE) is not None
    )


def record_sample(root, cif, confidence_file, sample_id, score_key):
    confidence = read_json(confidence_file, {})
    score = float(confidence[score_key])
    if not math.isfinite(score) or not cif_has_atoms(cif):
        raise ValueError(f"Invalid coordinate or confidence output: {cif}")
    return {
        "sample_id": sample_id, "cif": relative(cif, root), "cif_sha256": hash_file(cif),
        "confidence": score, "confidence_json": relative(confidence_file, root),
        "confidence_sha256": hash_file(confidence_file),
    }


def collect_samples(model, input_id, output, root=ROOT):
    samples = []
    if model == "af3":
        ranking = output / input_id / f"{input_id}_ranking_scores.csv"
        with ranking.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        if {(int(row["seed"]), int(row["sample"])) for row in rows} != {(SEED, index) for index in range(SAMPLE_COUNT)}:
            raise ValueError(f"AF3 ranking CSV did not contain seed {SEED} and samples 0–{SAMPLE_COUNT - 1}")
        for row in sorted(rows, key=lambda item: -float(item["ranking_score"])):
            sample_id = f'seed-{SEED}_sample-{row["sample"]}'
            sample_dir = ranking.parent / sample_id
            cif, = list(sample_dir.glob("*_model.cif"))
            confidence_file, = list(sample_dir.glob("*_summary_confidences.json"))
            sample = record_sample(root, cif, confidence_file, sample_id, "ranking_score")
            all_confidences, = [file for file in sample_dir.glob("*_confidences.json") if file != confidence_file]
            sample["full_confidence_json"] = relative(all_confidences, root)
            sample["full_confidence_sha256"] = hash_file(all_confidences)
            ranking_score = float(row["ranking_score"])
            if not math.isfinite(ranking_score) or abs(sample["confidence"] - ranking_score) > 0.00501:
                raise ValueError(f"AF3 rank CSV and rounded summary score differ for {sample_id}")
            sample["confidence"] = ranking_score
            samples.append(sample)
    else:
        sample_dir = output / f"boltz_results_{input_id}" / "predictions" / input_id
        for native_rank in range(SAMPLE_COUNT):
            stem = f"{input_id}_model_{native_rank}"
            confidence_file = sample_dir / f"confidence_{stem}.json"
            sample = record_sample(root, sample_dir / f"{stem}.cif", confidence_file, native_rank, "confidence_score")
            sample["native_rank"] = native_rank
            samples.append(sample)
    if len(samples) != SAMPLE_COUNT:
        raise ValueError(f"Expected {SAMPLE_COUNT} samples, got {len(samples)}")
    for rank, sample in enumerate(samples, 1):
        sample["rank"] = rank
    return samples


def valid_saved_samples(samples, root=ROOT):
    if [sample.get("rank") for sample in samples] != list(range(1, SAMPLE_COUNT + 1)):
        return False
    try:
        return all(
            hash_file(root / sample["cif"]) == sample["cif_sha256"]
            and hash_file(root / sample["confidence_json"]) == sample["confidence_sha256"]
            and (
                "full_confidence_json" not in sample
                or (
                    (root / sample["full_confidence_json"]).is_file()
                    and (
                        "full_confidence_sha256" not in sample
                        or hash_file(root / sample["full_confidence_json"]) == sample["full_confidence_sha256"]
                    )
                )
            )
            for sample in samples
        )
    except (OSError, KeyError, TypeError):
        return False


def job_command(model, meta, source, output, mode, input_dir=False):
    if model == "af3":
        command = [
            meta["python"], "-u", meta["runner"], f"--{'input_dir' if input_dir else 'json_path'}={source}",
            f"--model_dir={Path(meta['checkpoint']).parent}", f"--output_dir={output}",
            "--norun_data_pipeline", f"--num_diffusion_samples={SAMPLE_COUNT}",
            f"--jax_compilation_cache_dir={RESULTS / 'jax_cache'}",
        ]
        environment = {"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "PYTHONUNBUFFERED": "1"}
        if mode in {"unified", "unified_xla"}:
            environment.update({"TF_FORCE_UNIFIED_MEMORY": "true", "XLA_CLIENT_MEM_FRACTION": "3.2"})
        if mode in {"xla", "unified_xla"}:
            command.append("--flash_attention_implementation=xla")
    else:
        # The installed Boltz 2.2.1 modulo-based chunking makes option 2 use
        # chunks [3, 2] and option 3 use [2, 2, 1] for five diffusion samples.
        # Option 6 uses five single-sample chunks for this installed version.
        parallel = {"normal": 2, "serial_samples": 6}.get(mode, 3)
        command = [
            meta["executable"], "predict", str(source), "--out_dir", str(output),
            "--cache", meta["cache"], "--checkpoint", meta["checkpoint"], "--model", "boltz2",
            "--seed", str(SEED), "--diffusion_samples", str(SAMPLE_COUNT), "--max_parallel_samples", str(parallel),
            "--accelerator", "gpu", "--devices", "1", "--output_format", "mmcif", "--num_workers", "0",
        ]
        if mode == "no_kernels":
            command.append("--no_kernels")
        environment = {"PYTHONUNBUFFERED": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    return command, environment


def tail(path, lines=35):
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - 32_768))
        output = stream.read().decode(errors="replace").splitlines()
    return "\n".join(line for line in output[-lines:] if line.strip())


def preflight(model, meta, requests):
    if not requests:
        return {}, None
    process = subprocess.run(
        [meta["python"], "-u", "-c", PREFLIGHT, model, meta.get("cache", "")],
        input=json.dumps(requests), capture_output=True, text=True, errors="replace",
    )
    log = RESULTS / f"{model}_preflight.log"
    log.write_text(process.stdout + process.stderr)
    marker = next((line for line in process.stdout.splitlines() if line.startswith("RL_PREFLIGHT=")), None)
    if process.returncode or marker is None:
        return {}, f"Native input validator exited {process.returncode}; see {relative(log)}. {tail(log, 10)}"
    return json.loads(marker.removeprefix("RL_PREFLIGHT=")), None


def prepare_job(model, input_id, source, metadata, protocol):
    job = RESULTS / model / input_id
    status_path = job / "status.json"
    previous = read_json(status_path, {})
    signature = {"input_sha256": hash_file(source), "checkpoint_sha256": metadata["checkpoint_sha256"]}
    same_input = (
        previous.get("signature") == signature and previous.get("model", {}).get("version") == metadata["version"]
        and previous.get("protocol") == protocol
    )
    if same_input and previous["state"] == "complete" and valid_saved_samples(previous.get("samples", [])):
        print(f"{model} {input_id}: verified existing {SAMPLE_COUNT} samples", flush=True)
        return

    job.mkdir(parents=True, exist_ok=True)
    attempts = list(previous.get("attempts", []))
    status = {
        "input_id": input_id, "model": metadata, "protocol": protocol, "signature": signature,
        "input_file": relative(source), "state": "running", "reason": None, "attempts": attempts, "samples": [],
    }
    if same_input and previous["state"] in {"running", "failed"}:
        # Recover outputs if the driver stopped after the native writer completed.
        for attempt in reversed(attempts):
            if attempt.get("signature") != signature or attempt.get("model_version") != metadata["version"]:
                continue
            try:
                samples = collect_samples(model, input_id, ROOT / attempt["output"])
            except (OSError, TypeError, KeyError, ValueError):
                continue
            status.update(state="complete", samples=samples, command=attempt["command"], completed_at=now())
            write_json(status_path, status)
            print(f"{model} {input_id}: recovered existing {SAMPLE_COUNT} samples", flush=True)
            return

    return status


def launch(command, overrides, logfile, lock_fd):
    with logfile.open("w") as stream:
        stream.write(shlex.join(command) + "\n")
        stream.flush()
        try:
            process = subprocess.run(
                command, cwd=ROOT, env=os.environ | overrides, stdout=stream,
                stderr=subprocess.STDOUT, pass_fds=(lock_fd,),
            )
            return process.returncode
        except OSError as exc:
            stream.write(str(exc) + "\n")
            return None


def run_job(model, input_id, source, metadata, protocol, lock_fd):
    status = prepare_job(model, input_id, source, metadata, protocol)
    if status is None:
        return
    job = RESULTS / model / input_id
    status_path = job / "status.json"
    attempts = status["attempts"]
    signature = status["signature"]
    mode = "normal"
    tried = set()
    while mode and mode not in tried:
        tried.add(mode)
        index = len(attempts) + 1
        output = job / f"attempt-{index:03d}"
        logfile = job / f"attempt-{index:03d}.log"
        command, overrides = job_command(model, metadata, source, output, mode)
        attempt = {
            "mode": mode, "command": command, "environment": overrides, "output": relative(output),
            "log": relative(logfile), "started_at": now(), "signature": signature, "model_version": metadata["version"],
        }
        attempts.append(attempt)
        status["command"] = command
        write_json(status_path, status)
        print(f"{model} {input_id}: running ({mode}), log {relative(logfile)}", flush=True)
        attempt["returncode"] = launch(command, overrides, logfile, lock_fd)
        attempt["ended_at"] = now()
        excerpt = tail(logfile)
        try:
            samples = collect_samples(model, input_id, output)
        except (OSError, TypeError, KeyError, ValueError) as exc:
            attempt["reason"] = f"Native run exit {attempt['returncode']}; missing or invalid samples ({exc}).\n{excerpt}"
            if OOM.search(excerpt):
                retry = {
                    "af3": {"normal": "unified", "xla": "unified_xla"},
                    "boltz2": {"normal": "lower_memory", "lower_memory": "serial_samples", "no_kernels": "serial_samples"},
                }
                next_mode = retry[model].get(mode)
            elif model == "boltz2" and re.search(r"cuequivariance|no kernel image|invalid device function", excerpt, re.I):
                next_mode = "no_kernels"
            elif model == "af3" and "triton" in excerpt.lower() and "error" in excerpt.lower():
                next_mode = "unified_xla" if mode == "unified" else "xla"
            else:
                next_mode = None
            if next_mode and next_mode not in tried:
                mode = next_mode
                continue
            status.update(state="failed", reason=attempt["reason"], completed_at=now())
        else:
            status.update(state="complete", samples=samples, completed_at=now())
        write_json(status_path, status)
        print(f"{model} {input_id}: {status['state']} ({relative(logfile)})", flush=True)
        return


def run_af3_batch(requests, metadata, protocol, lock_fd):
    pending = []
    for request in requests:
        input_id = request["id"]
        source = Path(request["file"])
        status = prepare_job("af3", input_id, source, metadata, protocol)
        if status is not None:
            pending.append((input_id, source, status))
    if len(pending) < 2:
        for input_id, source, _ in pending:
            run_job("af3", input_id, source, metadata, protocol, lock_fd)
        return

    parent = RESULTS / "af3" / "_batches"
    parent.mkdir(parents=True, exist_ok=True)
    batch = Path(tempfile.mkdtemp(prefix="batch-", dir=parent))
    inputs = batch / "inputs"
    inputs.mkdir()
    for input_id, source, _ in pending:
        (inputs / f"{input_id}.json").symlink_to(source)
    output = batch / "output"
    logfile = batch / "run.log"
    command, overrides = job_command("af3", metadata, inputs, output, "normal", input_dir=True)
    started = now()
    for input_id, _, status in pending:
        status["attempts"].append({
            "mode": "batch", "command": command, "environment": overrides, "output": relative(output),
            "log": relative(logfile), "started_at": started, "signature": status["signature"],
            "model_version": metadata["version"],
        })
        status["command"] = command
        write_json(RESULTS / "af3" / input_id / "status.json", status)
    print(f"af3 batch: {len(pending)} input(s), log {relative(logfile)}", flush=True)
    code = launch(command, overrides, logfile, lock_fd)
    for input_id, source, status in pending:
        attempt = status["attempts"][-1]
        attempt.update(returncode=code, ended_at=now())
        status_path = RESULTS / "af3" / input_id / "status.json"
        try:
            samples = collect_samples("af3", input_id, output)
        except (OSError, TypeError, KeyError, ValueError) as exc:
            attempt["reason"] = f"AF3 batch exited {code}, incomplete output for {input_id}: {exc}"
            write_json(status_path, status)
            run_job("af3", input_id, source, metadata, protocol, lock_fd)
        else:
            status.update(state="complete", samples=samples, completed_at=now())
            write_json(status_path, status)
            print(f"af3 {input_id}: complete ({relative(logfile)})", flush=True)


def blocked_status(model, input_id, state, reason, metadata, protocol, *, origin="native_runner"):
    path = RESULTS / model / input_id / "status.json"
    previous = read_json(path, {})
    write_json(path, {
        "input_id": input_id, "model": metadata, "protocol": protocol, "state": state,
        "origin": origin,
        "reason": reason, "samples": [], "attempts": previous.get("attempts", []), "completed_at": now(),
    })
    print(f"{model} {input_id}: {state} ({reason.splitlines()[0]})", flush=True)


def get_arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--discover", action="store_true", help="Check explicitly configured model installations and GPU availability")
    cli.add_argument("--validate-only", action="store_true", help="Use model parsers on CPU without launching inference")
    cli.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    cli.add_argument("--ids", nargs="+", help="Prepared input IDs, in requested run order")
    cli.add_argument("--af3-batch-size", type=int, default=1, help="AF3 inputs per process, 1 by default")
    cli.add_argument("--af3-python", type=Path)
    cli.add_argument("--af3-runner", type=Path)
    cli.add_argument("--af3-model-dir", type=Path)
    cli.add_argument("--boltz-python", type=Path)
    cli.add_argument("--boltz-cache", type=Path)
    return cli.parse_args()


def main():
    args = get_arguments()
    if args.af3_batch_size < 1:
        raise SystemExit("--af3-batch-size must be positive")
    installation = discover(args)
    if args.discover:
        print(json.dumps(installation, indent=2))
        return 0
    prepared = read_json(DATA / "prepared.json")
    sidecar = read_json(DATA / "model_inputs.json")
    if not prepared or not sidecar:
        raise SystemExit(f"Missing input preparation records in {DATA}")
    inputs = {item["id"]: item for item in prepared["inputs"]}
    selected = list(dict.fromkeys(args.ids or inputs))
    if unknown := sorted(set(selected) - inputs.keys()):
        raise SystemExit("Unknown prepared input IDs: " + ", ".join(unknown))
    RESULTS.mkdir(exist_ok=True, parents=True)
    lock = (RESULTS / ".inference.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("Another runner is already active in these results")
    for model in args.models:
        meta = installation["models"][model]
        if "checkpoint" in meta:
            meta["checkpoint_sha256"] = hash_file(Path(meta["checkpoint"]))
    write_json(RESULTS / "environment.json", installation)
    protocol = {"seed": SEED, "diffusion_samples": SAMPLE_COUNT, "templates": False,
                "external_msa": False, "explicit_restraints": False, "explicit_additives": False}
    any_failures = False
    for model in args.models:
        meta = installation["models"][model]
        suffix = "json" if model == "af3" else "yaml"
        requests = []
        for input_id in selected:
            record = sidecar["inputs"].get(input_id, {}).get(model, {})
            if record.get("state") == "unsupported":
                blocked_status(
                    model, input_id, "unsupported",
                    record.get("reason") or "Preparation rejected this input", meta, protocol,
                    origin="input_preparation",
                )
                any_failures = True
                continue
            if "error" in meta or record.get("state") == "unavailable":
                blocked_status(
                    model, input_id, "unavailable",
                    meta.get("error") or record["reason"], meta, protocol,
                )
                any_failures = True
                continue
            source = ROOT / (record.get("input_file") or str(DATA / "inputs" / model / f"{input_id}.{suffix}"))
            if not source.is_file():
                blocked_status(model, input_id, "missing_input", f"Prepared model input unavailable: {relative(source)}", meta, protocol)
                any_failures = True
                continue
            requests.append({"id": input_id, "file": str(source), "chains": inputs[input_id]["chains"]})
        validation, preflight_error = preflight(model, meta, requests)
        if preflight_error:
            any_failures = True
        runnable = []
        for request in requests:
            input_id = request["id"]
            if preflight_error:
                blocked_status(model, input_id, "unavailable", preflight_error, meta, protocol)
            elif validation[input_id]:
                blocked_status(model, input_id, "unsupported", validation[input_id], meta, protocol)
                any_failures = True
            elif args.validate_only:
                print(f"{model} {input_id}: native parser preserved RNA CCD sequence", flush=True)
            elif not installation["gpu"]:
                if prepare_job(model, input_id, Path(request["file"]), meta, protocol) is not None:
                    blocked_status(
                        model, input_id, "unavailable", "nvidia-smi did not report an NVIDIA GPU",
                        meta, protocol,
                    )
                    any_failures = True
            else:
                runnable.append(request)
        if model == "af3" and args.af3_batch_size > 1:
            runnable.sort(key=lambda request: sum(map(len, request["chains"])))
            for offset in range(0, len(runnable), args.af3_batch_size):
                run_af3_batch(runnable[offset:offset + args.af3_batch_size], meta, protocol, lock.fileno())
        else:
            for request in runnable:
                run_job(model, request["id"], Path(request["file"]), meta, protocol, lock.fileno())
        for request in runnable:
            status = read_json(RESULTS / model / request["id"] / "status.json")
            any_failures |= status["state"] != "complete"
    lock.close()
    return int(any_failures)


if __name__ == "__main__":
    sys.exit(main())
