#!/usr/bin/env python3
"""Run independent seed and RNA-MSA arms for the RNA–ligand benchmark."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass, replace
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

import rl_infer as native

ROOT = native.ROOT
BASE_DATA = native.DATA
BASE_RESULTS = native.RESULTS
DATA = ROOT / "data/rl_benchmark_msa"
RESULTS = ROOT / "results/rl_benchmark_msa"
RESULTS_50 = ROOT / "results/rl_benchmark_50"
RESULTS_200 = ROOT / "results/rl_benchmark_200"
FOUR_SEEDS = (42, 43, 44, 45)
TEN_SEEDS = tuple(range(42, 52))
FORTY_SEEDS = tuple(range(42, 82))
AF3_SEED_SHARD = 4
PILOT_IDS = ("8CF2_C", "8KHH_C", "9J9X_IA")


@dataclass(frozen=True)
class Arm:
    model: str
    external_msa: bool
    seeds: tuple[int, ...] = FOUR_SEEDS
    count: int = 5
    step_scale: float = 1.5

    @property
    def budget(self):
        return len(self.seeds) * self.count

    @property
    def protocol(self):
        return {
            "seeds": list(self.seeds), "diffusion_samples_per_seed": self.count,
            "candidate_budget": self.budget,
            "external_msa": self.external_msa, "sampling_steps": 200,
            "recycling_steps": 10 if self.model == "af3" else 3,
            "step_scale": self.step_scale, "templates": False,
            "explicit_restraints": False, "explicit_additives": False, "use_potentials": False,
        }


ARMS = {
    "af3_query_4x5": Arm("af3", False),
    "af3_msa_4x5": Arm("af3", True),
    "boltz2_query_4x5": Arm("boltz2", False),
    "af3_query_1x20": Arm("af3", False, (42,), 20),
    "af3_msa_1x20": Arm("af3", True, (42,), 20),
    "boltz2_query_1x20": Arm("boltz2", False, (42,), 20),
    "boltz2_query_4x5_scale_1_2": Arm("boltz2", False, step_scale=1.2),
}
MAIN_ARMS = tuple(ARMS)[:3]


def arms_for_budget(budget):
    if budget == 20:
        return ARMS
    limits = {50: TEN_SEEDS, 200: FORTY_SEEDS}
    if budget not in limits:
        raise ValueError(f"Unsupported candidate budget: {budget}")
    return {name: replace(ARMS[name], seeds=limits[budget]) for name in MAIN_ARMS}


def eligible_200(input_ids, baseline):
    return [
        input_id for input_id in input_ids
        if all(
            baseline["inputs"].get(input_id, {}).get(model, {}).get("state") == "ready"
            for model in ("af3", "boltz2")
        )
    ]


def input_path(arm, input_id):
    if arm.external_msa:
        return DATA / "msa_inputs" / f"{input_id}.json"
    suffix = "json" if arm.model == "af3" else "yaml"
    return BASE_DATA / "inputs" / arm.model / f"{input_id}.{suffix}"


def global_rank(samples, seeds):
    order = {seed: index for index, seed in enumerate(seeds)}
    ranked = sorted(samples, key=lambda row: (-row["confidence"], order[row["seed"]], row["native_rank"]))
    return [dict(row, rank=rank) for rank, row in enumerate(ranked, 1)]


def boltz_parallel(count, mode):
    # 2.2.1 passes count % option + 1 to torch.chunk. Both ordinary modes
    # target chunks of at most three samples before reducing peak memory.
    return {
        5: {"normal": 2, "lower_memory": 3, "serial": 6, "no_kernels": 6},
        20: {"normal": 7, "lower_memory": 11, "serial": 21, "no_kernels": 21},
    }[count][mode]


def stage_af3(source, target, seeds):
    payload = native.read_json(source)
    payload["modelSeeds"] = list(seeds)
    native.write_json(target, payload)


def native_samples(arm, input_id, output, seeds, *, selected_seeds=None):
    if arm.model == "boltz2":
        seed, = seeds
        directory = output / f"boltz_results_{input_id}" / "predictions" / input_id
        return [
            dict(native.record_sample(
                ROOT, directory / f"{input_id}_model_{rank}.cif",
                directory / f"confidence_{input_id}_model_{rank}.json",
                f"seed-{seed}_native-rank-{rank}", "confidence_score",
            ), seed=seed, native_rank=rank)
            for rank in range(arm.count)
        ]

    directory = output / input_id
    ranking = directory / f"{input_id}_ranking_scores.csv"
    with ranking.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(seed, index) for seed in seeds for index in range(arm.count)}
    found = {(int(row["seed"]), int(row["sample"])) for row in rows}
    if found != expected or len(rows) != len(expected):
        raise ValueError(f"Expected {len(expected)} unique AF3 samples for seeds {seeds}, found {len(rows)}")
    samples = []
    for seed in seeds if selected_seeds is None else selected_seeds:
        seed_rows = sorted(
            (row for row in rows if int(row["seed"]) == seed),
            key=lambda row: (-float(row["ranking_score"]), int(row["sample"])),
        )
        for rank, row in enumerate(seed_rows):
            sample_id = f"seed-{seed}_sample-{row['sample']}"
            folder = directory / sample_id
            stem = f"{input_id}_{sample_id}"
            sample = native.record_sample(
                ROOT, folder / f"{stem}_model.cif",
                folder / f"{stem}_summary_confidences.json", sample_id, "ranking_score",
            )
            score = float(row["ranking_score"])
            if not math.isfinite(score) or abs(score - sample["confidence"]) > 0.00501:
                raise ValueError(f"AF3 rank CSV and rounded summary differ for {sample_id}")
            full = folder / f"{stem}_confidences.json"
            samples.append(dict(
                sample, seed=seed, native_rank=rank, confidence=score,
                full_confidence_json=native.relative(full), full_confidence_sha256=native.hash_file(full),
            ))
    return samples


def same_native_command(model, received, expected):
    if model == "af3":
        ignore = ("--input_dir=", "--json_path=", "--output_dir=")
        return [x for x in received if not x.startswith(ignore)] == [x for x in expected if not x.startswith(ignore)]
    return received == expected


def audit_baseline(arm, input_id, source, metadata):
    if arm.external_msa or arm.count != 5 or 42 not in arm.seeds or arm.step_scale != 1.5:
        return [], {"state": "ineligible", "reason": "Different MSA or sampling settings"}
    path = BASE_RESULTS / arm.model / input_id / "status.json"
    audit = {"state": "rejected", "status": native.relative(path), "seed": 42}
    try:
        status = native.read_json(path, {})
        expected_protocol = {
            "seed": 42, "diffusion_samples": 5, "templates": False, "external_msa": False,
            "explicit_restraints": False, "explicit_additives": False,
        }
        expected_signature = {
            "input_sha256": native.hash_file(source), "checkpoint_sha256": metadata["checkpoint_sha256"],
        }
        if status.get("state") != "complete" or status.get("protocol") != expected_protocol:
            raise ValueError("baseline not complete under the same protocol")
        if status["signature"] != expected_signature or status["model"]["version"] != metadata["version"]:
            raise ValueError("baseline input, checkpoint, or native version differs")
        if ROOT / status["input_file"] != source or not native.valid_saved_samples(status["samples"]):
            raise ValueError("baseline input path, sample count, or stored sample hashes differ")
        command = status["command"]
        attempt = next(item for item in reversed(status["attempts"]) if item["command"] == command)
        output = ROOT / attempt["output"]
        expected, env = native.job_command(arm.model, metadata, source, output, "normal")
        if not same_native_command(arm.model, command, expected) or attempt["environment"] != env:
            raise ValueError("baseline executed different native flags or environment")
        recovered = native_samples(arm, input_id, output, (42,))
        for raw, saved in zip(recovered, status["samples"]):
            keys = ("cif", "cif_sha256", "confidence", "confidence_json", "confidence_sha256")
            if any(raw[key] != saved[key] for key in keys):
                raise ValueError("baseline native output differs from its saved status")
        audit.update(
            state="verified", signature=expected_signature, model_version=metadata["version"],
            command=command, environment=env, samples=len(recovered), status_sha256=native.hash_file(path),
        )
        return recovered, audit
    except (KeyError, TypeError, ValueError, OSError, StopIteration) as exc:
        audit["reason"] = str(exc)
        return [], audit


def valid_seed(samples, count):
    if len(samples) != count or {s.get("native_rank") for s in samples} != set(range(count)):
        return False
    try:
        if len({s["sample_id"] for s in samples}) != count:
            return False
        for sample in samples:
            if not math.isfinite(sample["confidence"]):
                return False
            pairs = [("cif", "cif_sha256"), ("confidence_json", "confidence_sha256")]
            if "full_confidence_json" in sample:
                pairs.append(("full_confidence_json", "full_confidence_sha256"))
            if any(native.hash_file(ROOT / sample[path]) != sample[digest] for path, digest in pairs):
                return False
    except (KeyError, TypeError, OSError):
        return False
    return True


def audit_prior_20(arm_name, input_id, source, signature):
    path = RESULTS / arm_name / input_id / "status.json"
    audit = {"state": "rejected", "status": native.relative(path), "seeds": list(FOUR_SEEDS)}
    try:
        raw = path.read_bytes()
        status = json.loads(raw)
        if status["state"] != "complete" or status["protocol"] != ARMS[arm_name].protocol:
            raise ValueError("archived run is incomplete or uses a different 20-candidate protocol")
        if (
            status["signature"] != signature
            or status["model"]["version"] != signature["model_version"]
            or status["model"]["checkpoint_sha256"] != signature["checkpoint_sha256"]
            or ROOT / status["input_file"] != source
            or status["input_id"] != input_id
            or status["arm"] != arm_name
        ):
            raise ValueError("archived model, checkpoint, arm or input signature differs")
        samples = status["samples"]
        offers = defaultdict(list)
        for sample in samples:
            offers[sample["seed"]].append(sample)
        if (
            set(offers) != set(FOUR_SEEDS)
            or not all(valid_seed(offers[seed], ARMS[arm_name].count) for seed in FOUR_SEEDS)
            or samples != global_rank(samples, FOUR_SEEDS)
        ):
            raise ValueError("archived seeds, ranks or artifact hashes failed verification")
        audit.update(
            state="verified", signature=signature, samples=len(samples),
            status_sha256=hashlib.sha256(raw).hexdigest(),
        )
        return samples, audit
    except (KeyError, TypeError, ValueError, OSError) as exc:
        audit["reason"] = str(exc)
        return [], audit


def verified_seed_groups(samples, seeds, count, existing=()):
    by_seed = defaultdict(list)
    for sample in samples:
        by_seed[sample["seed"]].append(sample)
    taken = {sample["cif_sha256"] for sample in existing}
    verified = []
    for seed in seeds:
        group = by_seed[seed]
        if not valid_seed(group, count):
            continue
        hashes = {sample["cif_sha256"] for sample in group}
        if len(hashes) == count and not taken.intersection(hashes):
            verified.extend(group)
            taken.update(hashes)
    return verified


def recover_prior_af3(job, attempt, metadata, seeds, existing):
    arm = job.arm
    attempt_seeds = tuple(attempt["seeds"])
    wanted = tuple(seed for seed in seeds if seed in attempt_seeds)
    if not wanted:
        return [], None
    if len(set(attempt_seeds)) != len(attempt_seeds) or set(attempt_seeds) - set(FORTY_SEEDS):
        raise ValueError("archived attempt did not specify unique seeds from the earlier protocol")
    output = (ROOT / attempt["output"]).resolve()
    if not output.is_relative_to((RESULTS_200 / job.arm_name).resolve()):
        raise ValueError("archived attempt output is outside its 200-candidate arm")

    command = attempt["command"]
    shared = attempt["batch"]
    flag = "--input_dir=" if shared else "--json_path="
    staged_arg, = [part.removeprefix(flag) for part in command if part.startswith(flag)]
    staged = Path(staged_arg).resolve()
    staging_root = (DATA / "run_inputs_200" / job.arm_name).resolve()
    if not staged.is_relative_to(staging_root):
        raise ValueError("archived staged input is outside its 200-candidate arm")
    staged_json = staged / f"{job.input_id}.json" if shared else staged
    expected_input = native.read_json(job.source) | {"modelSeeds": list(attempt_seeds)}
    if native.read_json(staged_json) != expected_input:
        raise ValueError("archived staged AF3 input differs from the active RNA, ligand, MSA or seeds")

    mode = attempt["mode"]
    if mode not in {"normal", "unified", "unified_xla"}:
        raise ValueError("archived AF3 mode did not match an allowed native mode")
    buckets = [part.removeprefix("--buckets=") for part in command if part.startswith("--buckets=")]
    if len(buckets) > 1 or (buckets and not buckets[0].isdigit()):
        raise ValueError("archived AF3 input has an invalid native bucket")
    expected, env = native_command(
        arm, metadata, staged, output, attempt_seeds, mode, input_dir=shared,
        buckets=buckets[0] if buckets else None,
    )
    if command != expected or attempt["environment"] != env:
        raise ValueError("archived AF3 command or environment differs from the native protocol")

    ranking = output / job.input_id / f"{job.input_id}_ranking_scores.csv"
    if not ranking.is_file():
        return [], None
    collected = []
    for seed in wanted:
        try:
            collected.extend(native_samples(arm, job.input_id, output, attempt_seeds, selected_seeds=(seed,)))
        except (KeyError, OSError, TypeError, ValueError):
            continue
    verified = verified_seed_groups(collected, wanted, arm.count, existing)
    if not verified:
        return [], None
    return verified, {
        "seeds": sorted({sample["seed"] for sample in verified}),
        "ranking_csv": native.relative(ranking), "ranking_sha256": native.hash_file(ranking),
        "staged_input": native.relative(staged_json), "staged_input_sha256": native.hash_file(staged_json),
        "command": command, "environment": env, "log": attempt["log"], "started_at": attempt["started_at"],
    }


def audit_prior_200(job):
    path = RESULTS_200 / job.arm_name / job.input_id / "status.json"
    audit = {"state": "rejected", "status": native.relative(path)}
    signature = job.status["signature"]
    try:
        raw = path.read_bytes()
        status = json.loads(raw)
        if status["state"] not in {"complete", "pending", "running", "failed"}:
            raise ValueError(f"archived run is {status['state']}")
        earlier = replace(ARMS[job.arm_name], seeds=FORTY_SEEDS)
        if (
            status["protocol"] != earlier.protocol
            or status["signature"] != signature
            or status["model"]["version"] != signature["model_version"]
            or status["model"]["checkpoint_sha256"] != signature["checkpoint_sha256"]
            or ROOT / status["input_file"] != job.source
            or status["input_id"] != job.input_id
            or status["arm"] != job.arm_name
        ):
            raise ValueError("archived model, checkpoint, arm, physics or input signature differs")
        existing = job.status["samples"]
        recorded = verified_seed_groups(status["samples"], job.missing, job.arm.count, existing)
        verified = list(recorded)
        recovered_attempts = []
        if job.arm.model == "af3":
            for attempt in reversed(status["attempts"]):
                if attempt.get("ended_at"):
                    continue
                found = {sample["seed"] for sample in verified}
                remaining = tuple(seed for seed in job.missing if seed not in found)
                try:
                    recovered, provenance = recover_prior_af3(
                        job, attempt, status["model"], remaining, existing + verified,
                    )
                except (KeyError, OSError, TypeError, ValueError) as exc:
                    audit.setdefault("recovery_errors", []).append(str(exc))
                    continue
                verified.extend(recovered)
                if provenance:
                    recovered_attempts.append(provenance)
        recorded_seeds = sorted({sample["seed"] for sample in recorded})
        recovered_seeds = sorted({seed for attempt in recovered_attempts for seed in attempt["seeds"]})
        audit.update(
            state="verified", signature=signature, samples=len(verified),
            status_sha256=hashlib.sha256(raw).hexdigest(), recorded_seeds=recorded_seeds,
            recovered_seeds=recovered_seeds, recovered_attempts=recovered_attempts,
        )
        return verified, audit
    except (KeyError, TypeError, ValueError, OSError) as exc:
        audit["reason"] = str(exc)
        return [], audit


def af3_identity(payload):
    # The MSA and model seeds are the only input fields allowed to vary.
    copy = dict(payload)
    copy.pop("modelSeeds", None)
    copy["sequences"] = [
        {"rna": {key: value for key, value in item["rna"].items() if key not in {"unpairedMsa", "unpairedMsaPath"}}}
        if "rna" in item else item for item in payload["sequences"]
    ]
    for item in copy["sequences"]:
        if "rna" in item:
            item["rna"]["unpairedMsa"] = ""
    return copy


def validate_input(arm, input_id, source):
    if arm.model != "af3":
        return
    data = native.read_json(source)
    query = native.read_json(input_path(ARMS["af3_query_4x5"], input_id))
    if data["name"] != input_id or data["modelSeeds"] != [42] or af3_identity(data) != af3_identity(query):
        raise ValueError("AF3 input changed fields beyond the RNA MSA")
    for item in data["sequences"]:
        if "rna" not in item:
            continue
        rna = item["rna"]
        msa = rna.get("unpairedMsa")
        if "unpairedMsaPath" in rna or not isinstance(msa, str) or bool(msa) != arm.external_msa:
            raise ValueError("AF3 RNA MSA does not match its arm or is not inline")
        if msa and (not msa.startswith(">") or "\n" not in msa):
            raise ValueError("AF3 RNA MSA is not an A3M payload")


@dataclass
class Job:
    arm_name: str
    input_id: str
    source: Path
    status: dict
    spec: Arm | None = None
    result_root: Path | None = None
    through_seed: int | None = None

    @property
    def arm(self):
        return self.spec or ARMS[self.arm_name]

    @property
    def folder(self):
        return (self.result_root or RESULTS) / self.arm_name / self.input_id

    @property
    def missing(self):
        found = {sample["seed"] for sample in self.status["samples"]}
        return tuple(seed for seed in self.arm.seeds if seed not in found)

    @property
    def queued(self):
        return tuple(seed for seed in self.missing if self.through_seed is None or seed <= self.through_seed)

    @property
    def af3_shard(self):
        seeds = self.queued
        return seeds[:AF3_SEED_SHARD] if self.arm.budget > 20 else seeds

    def add_samples(self, samples):
        seeds = {sample["seed"] for sample in samples}
        existing = [sample for sample in self.status["samples"] if sample["seed"] not in seeds]
        self.status["samples"] = global_rank(existing + samples, self.arm.seeds)

    def save(self, state, reason=None):
        self.status.update(state=state, reason=reason, updated_at=native.now())
        native.write_json(self.folder / "status.json", self.status)


def create_job(arm_name, input_id, source, metadata, *, arm=None, result_root=None, through_seed=None):
    arm = arm or ARMS[arm_name]
    signature = {
        "input_sha256": native.hash_file(source),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "model_version": metadata["version"],
    }
    folder = (result_root or RESULTS) / arm_name / input_id
    previous = native.read_json(folder / "status.json", {})
    old = previous.get("resume", previous)
    same = old.get("signature") == signature and old.get("protocol") == arm.protocol
    attempts = list(old.get("attempts", [])) if same else []
    status = {
        "input_id": input_id, "arm": arm_name, "model": metadata, "protocol": arm.protocol,
        "input_file": native.relative(source), "signature": signature, "attempts": attempts, "samples": [],
    }
    job = Job(arm_name, input_id, source, status, arm, result_root, through_seed)
    if same:
        by_seed = defaultdict(list)
        for sample in old.get("samples", []):
            by_seed[sample["seed"]].append(sample)
        if arm.budget == 50:
            job.add_samples(verified_seed_groups(old.get("samples", []), arm.seeds, arm.count))
        else:
            job.add_samples([
                sample for seed in arm.seeds if valid_seed(by_seed[seed], arm.count)
                for sample in by_seed[seed]
            ])
        for field in ("baseline_reuse", "prior_reuse", "prior_200_reuse"):
            if field in old:
                status[field] = old[field]
        for attempt in reversed(attempts):
            if attempt.get("ended_at") or not set(job.missing).intersection(attempt["seeds"]):
                continue
            try:
                recovered = native_samples(arm, input_id, ROOT / attempt["output"], tuple(attempt["seeds"]))
            except (OSError, KeyError, TypeError, ValueError) as exc:
                attempt.update(ended_at=native.now(), reason=f"Interrupted attempt: {exc}")
            else:
                job.add_samples([sample for sample in recovered if sample["seed"] in job.missing])
                attempt.update(ended_at=native.now(), recovered_after_interruption=True)
    if arm.budget == 50 and job.missing and "prior_200_reuse" not in status:
        samples, audit = audit_prior_200(job)
        status["prior_200_reuse"] = audit
        if samples:
            job.add_samples(samples)
            print(f"{arm_name} {input_id}: verified {len(samples)} candidates from the paused 200 run", flush=True)
    if arm.budget > 20 and set(job.missing).intersection(FOUR_SEEDS):
        samples, audit = audit_prior_20(arm_name, input_id, source, signature)
        status["prior_reuse"] = audit
        if samples:
            if arm.budget == 50:
                samples = verified_seed_groups(samples, job.missing, arm.count, status["samples"])
            else:
                missing = set(job.missing)
                samples = [sample for sample in samples if sample["seed"] in missing]
            job.add_samples(samples)
            print(f"{arm_name} {input_id}: verified archived 20-candidate pool", flush=True)
    if 42 in job.missing:
        samples, audit = audit_baseline(arm, input_id, source, metadata)
        status["baseline_reuse"] = audit
        if samples:
            job.add_samples(samples)
            print(f"{arm_name} {input_id}: verified and reused seed 42", flush=True)
    job.save("pending" if job.missing else "complete")
    return job


def native_command(arm, metadata, source, output, seeds, mode, *, input_dir=False, buckets=None):
    base_mode = mode if arm.model == "af3" else ("no_kernels" if mode == "no_kernels" else "normal")
    command, env = native.job_command(arm.model, metadata, source, output, base_mode, input_dir=input_dir)
    if arm.model == "af3":
        command = [
            f"--num_diffusion_samples={arm.count}" if part.startswith("--num_diffusion_samples=") else part
            for part in command
        ]
        if buckets:
            command.append(f"--buckets={buckets}")
    else:
        seed, = seeds
        for flag, value in (
            ("--seed", seed), ("--diffusion_samples", arm.count),
            ("--max_parallel_samples", boltz_parallel(arm.count, mode)),
        ):
            command[command.index(flag) + 1] = str(value)
        if arm.step_scale != 1.5:
            command.extend(("--step_scale", str(arm.step_scale)))
    return command, env


def next_retry(arm, mode, excerpt):
    if native.OOM.search(excerpt):
        if arm.model == "boltz2":
            return {"normal": "lower_memory", "lower_memory": "serial"}.get(mode)
        return {"normal": "unified", "unified": "unified_xla"}.get(mode)
    if arm.model == "boltz2" and re.search(r"cuequivariance|no kernel image|invalid device function", excerpt, re.I):
        return "no_kernels"
    if arm.model == "af3" and "triton" in excerpt.lower() and "error" in excerpt.lower():
        return "unified_xla"
    return None


def launch_batch(jobs, lock_fd, mode="normal", tokens=None, boltz_seed=None):
    # AF3 reads each case's own seed list; Boltz is invoked once for each seed.
    first = jobs[0]
    arm = first.arm
    shared = len(jobs) > 1
    directory = first.folder.parent / "_batches" if shared else first.folder
    directory.mkdir(parents=True, exist_ok=True)
    attempt_dir = Path(tempfile.mkdtemp(prefix="batch-" if shared else "attempt-", dir=directory))
    output = attempt_dir / "output"
    log = attempt_dir / "run.log"
    if arm.model == "af3":
        seeds_by_id = {job.input_id: job.af3_shard for job in jobs}
        staging_root = f"run_inputs_{arm.budget}" if arm.budget > 20 else "run_inputs"
        staging = DATA / staging_root / first.arm_name / attempt_dir.name
        for job in jobs:
            stage_af3(job.source, staging / f"{job.input_id}.json", seeds_by_id[job.input_id])
        source = staging if shared else staging / f"{first.input_id}.json"
    else:
        source = first.source
        seeds_by_id = {first.input_id: (boltz_seed,)}
    command, env = native_command(
        arm, first.status["model"], source, output, seeds_by_id[first.input_id], mode,
        input_dir=shared, buckets=tokens,
    )
    started = native.now()
    for job in jobs:
        job.status["attempts"].append({
            "mode": mode, "batch": shared, "command": command, "environment": env,
            "output": native.relative(output), "log": native.relative(log),
            "seeds": list(seeds_by_id[job.input_id]), "started_at": started,
        })
        job.save("running")
    print(
        f"{first.arm_name}: running {'/'.join(job.input_id for job in jobs)} "
        f"({mode}); {native.relative(log)}", flush=True,
    )
    code = native.launch(command, env, log, lock_fd)
    excerpt = native.tail(log)
    failed = []
    for job in jobs:
        attempt = job.status["attempts"][-1]
        attempt.update(returncode=code, ended_at=native.now())
        try:
            samples = native_samples(arm, job.input_id, output, seeds_by_id[job.input_id])
        except (OSError, KeyError, TypeError, ValueError) as exc:
            reason = f"Native run exit {code}; failed to collect seed(s) {seeds_by_id[job.input_id]} ({exc}).\n{excerpt}"
            attempt["reason"] = reason
            job.save("failed", reason)
            failed.append(job)
        else:
            job.add_samples(samples)
            job.save("pending" if job.missing else "complete")
            print(
                f"{job.arm_name} {job.input_id}: {job.status['state']} "
                f"{len(job.status['samples'])}/{arm.protocol['candidate_budget']} samples",
                flush=True,
            )
    return failed, excerpt, log


def run_with_retries(job, lock_fd, boltz_seed=None):
    mode, tried, tokens = "normal", set(), None
    while mode and mode not in tried:
        tried.add(mode)
        failed, excerpt, log = launch_batch([job], lock_fd, mode, tokens, boltz_seed)
        if not failed:
            return None
        mode = next_retry(job.arm, mode, excerpt)
        if mode and job.arm.model == "af3" and native.OOM.search(excerpt):
            counts = re.findall(r"(?i)input with (\d+) tokens", log.read_text(errors="replace"))
            tokens = int(counts[-1]) if counts else None
    return job.status["reason"]


def run_one(job, lock_fd):
    if job.arm.model == "af3":
        run_with_retries(job, lock_fd)
        return
    errors = []
    for seed in job.queued:
        reason = run_with_retries(job, lock_fd, seed)
        if reason:
            errors.append(reason)
    if errors:
        job.save("failed", "\n".join(errors))


def run_af3_jobs(jobs, lock_fd, batch_size):
    active = jobs
    while active:
        for index in range(0, len(active), batch_size):
            batch = active[index:index + batch_size]
            if len(batch) > 1:
                pending, _, _ = launch_batch(batch, lock_fd)
            else:
                pending = batch
            for job in pending:
                run_one(job, lock_fd)
        # A fatal target stays resumable while other targets get their next
        # bounded shard. Every successfully harvested shard is already saved.
        active = [job for job in active if job.queued and job.status["state"] != "failed"]


def block_job(arm_name, input_id, metadata, state, reason, *, arm=None, result_root=None):
    arm = arm or ARMS[arm_name]
    source = input_path(arm, input_id)
    job = Job(arm_name, input_id, source, {
        "input_id": input_id, "arm": arm_name, "model": metadata,
        "input_file": native.relative(source),
        "protocol": arm.protocol, "samples": [], "attempts": [],
    }, arm, result_root)
    previous = native.read_json(job.folder / "status.json", {})
    retained = previous.get("resume", previous)
    if retained.get("signature"):
        # Keep interrupted or completed output available for later verification
        # without publishing it as the result of the currently blocked job.
        fields = ("signature", "protocol", "input_file", "attempts", "samples", "baseline_reuse", "prior_reuse", "prior_200_reuse")
        job.status["resume"] = {key: retained[key] for key in fields if key in retained}
    job.save(state, reason)
    print(f"{arm_name} {input_id}: {state} ({reason})", flush=True)


def ready_input(arm, input_id, baseline, msa_manifest):
    base = baseline["inputs"].get(input_id, {}).get(arm.model, {})
    if base.get("state") != "ready":
        return "unsupported", base.get("reason") or "No validated baseline input"
    if arm.external_msa:
        record = msa_manifest.get("inputs", {}).get(input_id, {})
        if record.get("state") != "ready":
            detail = record.get("reason") or record.get("error") or "MSA preparation has not produced a validated input"
            return "missing_input", detail
        filename = record.get("input_file")
        if not filename or ROOT / filename != input_path(arm, input_id):
            return "missing_input", "MSA manifest does not identify the expected current input"
    if not input_path(arm, input_id).is_file():
        return "missing_input", "Validated model input file is missing"
    return None, None


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, choices=(20, 50, 200), default=20)
    parser.add_argument("--through-seed", type=int, help="With budget 50 or 200, finish only seeds up to this value")
    parser.add_argument("--arms", nargs="+", choices=tuple(ARMS), default=MAIN_ARMS)
    parser.add_argument("--ids", nargs="+", help="Prepared input IDs. Budgets above 20 default to chemically eligible inputs.")
    parser.add_argument("--af3-batch-size", type=int, default=12)
    parser.add_argument("--af3-python", type=Path)
    parser.add_argument("--af3-runner", type=Path)
    parser.add_argument("--af3-model-dir", type=Path)
    parser.add_argument("--boltz-python", type=Path)
    parser.add_argument("--boltz-cache", type=Path)
    return parser.parse_args()


def main():
    args = arguments()
    if args.af3_batch_size < 1:
        raise SystemExit("--af3-batch-size must be positive")
    arms = arms_for_budget(args.budget)
    if set(args.arms) - arms.keys():
        raise SystemExit(f"Budget {args.budget} supports only the three main arms")
    if args.through_seed is not None:
        if args.budget == 20:
            raise SystemExit("--through-seed requires budget 50 or 200")
        seeds = next(iter(arms.values())).seeds
        if args.through_seed not in seeds:
            raise SystemExit(f"--through-seed for budget {args.budget} requires a seed from {seeds[0]} to {seeds[-1]}")
    prepared = native.read_json(BASE_DATA / "prepared.json")
    baseline = native.read_json(BASE_DATA / "model_inputs.json")
    if not prepared or not baseline:
        raise SystemExit("The baseline prepared input records are missing")
    inputs = {record["id"]: record for record in prepared["inputs"]}
    if args.ids and (unknown := sorted(set(args.ids) - inputs.keys())):
        raise SystemExit("Unknown input IDs: " + ", ".join(unknown))
    if args.ids and any(name not in MAIN_ARMS for name in args.arms) and set(args.ids) - set(PILOT_IDS):
        raise SystemExit("Sensitivity arms are limited to the three approved pilot inputs")

    result_root = {20: RESULTS, 50: RESULTS_50, 200: RESULTS_200}[args.budget]
    result_root.mkdir(parents=True, exist_ok=True)
    baseline_lock = BASE_RESULTS / ".inference.lock"
    lock_path = baseline_lock if baseline_lock.is_file() else RESULTS / ".inference.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("rb" if baseline_lock.is_file() else "ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another benchmark runner is using the GPU")
        return infer(args, inputs, baseline, lock.fileno(), arms, result_root)


def infer(args, inputs, baseline, lock_fd, arms, result_root):
    installation = native.discover(args)
    for model in {arms[name].model for name in args.arms}:
        meta = installation["models"][model]
        if "checkpoint" in meta:
            meta["checkpoint_sha256"] = native.hash_file(Path(meta["checkpoint"]))
    native.write_json(result_root / "environment.json", installation)
    msa_manifest = native.read_json(DATA / "msa_manifest.json", {})
    cohort = eligible_200(inputs, baseline) if args.budget > 20 else list(inputs)
    if not (cohort or args.ids):
        raise SystemExit("No chemically eligible cases were found for the selected candidate budget")
    failures = False

    for arm_name in dict.fromkeys(args.arms):
        arm = arms[arm_name]
        metadata = installation["models"][arm.model]
        candidates = args.ids or (cohort if arm_name in MAIN_ARMS else PILOT_IDS)
        jobs = []
        for input_id in dict.fromkeys(candidates):
            state, reason = ready_input(arm, input_id, baseline, msa_manifest)
            if not state and ("error" in metadata or not installation["gpu"]):
                state, reason = "unavailable", metadata.get("error") or "No NVIDIA GPU found"
            source = input_path(arm, input_id)
            if not state:
                try:
                    validate_input(arm, input_id, source)
                except (KeyError, ValueError, TypeError) as exc:
                    state, reason = "unsupported", str(exc)
            if state:
                block_job(arm_name, input_id, metadata, state, reason, arm=arm, result_root=result_root)
                failures = True
                continue
            job = create_job(
                arm_name, input_id, source, metadata, arm=arm, result_root=result_root,
                through_seed=args.through_seed,
            )
            if job.queued:
                jobs.append(job)
            else:
                print(f"{arm_name} {input_id}: verified existing {len(job.status['samples'])} samples", flush=True)
        if arm.model == "af3":
            if args.af3_batch_size > 1:
                jobs.sort(key=lambda job: sum(map(len, inputs[job.input_id]["chains"])))
            run_af3_jobs(jobs, lock_fd, args.af3_batch_size)
        else:
            for job in jobs:
                run_one(job, lock_fd)
        failures = failures or any(job.queued for job in jobs)
    return int(failures)


if __name__ == "__main__":
    raise SystemExit(main())
