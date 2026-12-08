#!/usr/bin/env python3
"""Run and analyze the paired memory-phase control on IBM Marrakesh."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import random
import secrets
import sys
from tempfile import NamedTemporaryFile

from marrakesh_circuits import (
    BACKEND, HOLD_NS, LAYOUT, M, MASKS, O, R, TRANSFER,
    prepare_hardware, with_memory_phase, witness_circuit,
)


ACCOUNT = "quantum-memory-open"
DEFAULT_RUN_DIR = Path("marrakesh_dephasing_run")
PILOT_JOB_ID = "dcbem6o6hquc73a8vp6g"
ROUNDS, SHOTS_PER_PUB = 4, 64
ALPHA = 0.05


@dataclass(frozen=True)
class Pair:
    round: int
    basis: str
    mask: str
    first_phase: int

    @property
    def phases(self) -> tuple[int, int]:
        return self.first_phase, 1 - self.first_phase


def make_pairs(seed: int) -> list[Pair]:
    rng = random.Random(seed)
    pairs = []
    for round_index in range(1, ROUNDS + 1):
        settings = list(product("XYZ", MASKS))
        rng.shuffle(settings)
        pairs.extend(Pair(round_index, basis, mask, rng.getrandbits(1)) for basis, mask in settings)
    return pairs


def count_passes(bitstrings: list[str], basis: str, mask: str) -> int:
    if len(bitstrings) != SHOTS_PER_PUB or any(
        len(shot) != 2 or set(shot) - {"0", "1"} for shot in bitstrings
    ):
        raise ValueError(f"Expected {SHOTS_PER_PUB} two-bit outcomes for {basis} with mask {mask}.")
    expected_raw_parity = int(basis == "Y") ^ (mask.count("1") % 2)
    return sum(shot.count("1") % 2 == expected_raw_parity for shot in bitstrings)


def randomization_test(differences: list[int]) -> dict:
    # Each matched pair independently randomizes which slot receives the phase.
    # Enumerate all sign flips by counting the multiplicity of each integer sum.
    sums = Counter({0: 1})
    for difference in differences:
        updated = Counter()
        for current, multiplicity in sums.items():
            updated[current + difference] += multiplicity
            updated[current - difference] += multiplicity
        sums = updated
    observed = sum(differences)
    tail = sum(count for value, count in sums.items() if value >= observed)
    assignments = 1 << len(differences)
    return {
        "observed_pass_difference": observed,
        "matched_pairs": len(differences),
        "tail_assignments": tail,
        "total_assignments": assignments,
        "one_sided_p_value": tail / assignments,
        "alpha": ALPHA,
        "rejects_sharp_no_phase_effect_null": tail / assignments <= ALPHA,
    }


def rates(zero_passes: int, pi_passes: int, shots_per_phase: int) -> dict:
    zero, shifted = zero_passes / shots_per_phase, pi_passes / shots_per_phase
    return {
        "shots_per_phase": shots_per_phase,
        "phase_0_passes": zero_passes,
        "phase_pi_passes": pi_passes,
        "phase_0_pass_rate": zero,
        "phase_pi_pass_rate": shifted,
        "dephased_pass_rate": (zero + shifted) / 2,
        "phase_0_minus_dephased": (zero - shifted) / 2,
    }


def analyze(pairs: list[Pair], bitstrings_by_pub: list[list[str]]) -> dict:
    if len(bitstrings_by_pub) != 2 * len(pairs):
        raise ValueError(f"Expected {2 * len(pairs)} circuit results, received {len(bitstrings_by_pub)}.")
    passes = {basis: [0, 0] for basis in "XYZ"}
    shots = Counter()
    differences = []
    pair_counts = []
    for index, pair in enumerate(pairs):
        counts = [0, 0]
        for offset, phase in enumerate(pair.phases):
            counts[phase] = count_passes(bitstrings_by_pub[2 * index + offset], pair.basis, pair.mask)
        for phase, count in enumerate(counts):
            passes[pair.basis][phase] += count
        shots[pair.basis] += SHOTS_PER_PUB
        pair_counts.append({**asdict(pair), "phase_0_passes": counts[0], "phase_pi_passes": counts[1]})
        if pair.basis in "XY":
            differences.append(counts[0] - counts[1])

    if any(shots[basis] != ROUNDS * len(MASKS) * SHOTS_PER_PUB for basis in "XYZ"):
        raise ValueError("The result has an unexpected shot balance across bases.")
    by_basis = {basis: rates(*passes[basis], shots[basis]) for basis in "XYZ"}
    transverse = rates(
        passes["X"][0] + passes["Y"][0], passes["X"][1] + passes["Y"][1], shots["X"] + shots["Y"],
    )
    uniform = rates(sum(row[0] for row in passes.values()), sum(row[1] for row in passes.values()), sum(shots.values()))
    return {
        "hardware_shots": 2 * sum(shots.values()),
        "transverse_primary_test": {**transverse, **randomization_test(differences)},
        "by_basis": by_basis,
        "uniform_witness": uniform,
        "pair_counts": pair_counts,
    }


def write_json(path: Path, payload: dict) -> None:
    temporary = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def runtime_service(account: str):
    from qiskit_ibm_runtime import QiskitRuntimeService

    return QiskitRuntimeService(name=account)


def submit(args: argparse.Namespace) -> None:
    from qiskit import qpy
    from qiskit_ibm_runtime.server_side.sampler import SamplerV2

    if not args.dry_run and args.run_dir.exists():
        raise FileExistsError(f"{args.run_dir} already exists. Use collect for the saved job.")
    seed = secrets.randbits(128)
    pairs = make_pairs(seed)
    backend = runtime_service(args.account).backend(BACKEND)
    circuits, audit, hold_ticks, dt, phase_duration = prepare_hardware(backend)
    submitted = [circuits[pair.basis, pair.mask][phase] for pair in pairs for phase in pair.phases]
    total = len(submitted) * SHOTS_PER_PUB
    tag = f"marrakesh-memory-phase-{secrets.token_hex(12)}"
    options = {
        "twirling": {"enable_gates": False, "enable_measure": False},
        "dynamical_decoupling": {"enable": False},
        "execution": {"init_qubits": True, "meas_type": "classified"},
        "environment": {"job_tags": [tag]},
    }
    sampler = SamplerV2(mode=backend, options=options)
    print(f"{BACKEND}, R,S,M,O = 0,1,2,3, hold {hold_ticks * dt * 1e9:.2f} ns.")
    print(f"Verified {len(audit)} matched circuits. {len(pairs)} pairs, {total:,} hardware shots.")
    if args.dry_run:
        print("Local compilation and Sampler setup passed. QPU shots used: 0.")
        return

    folder = args.run_dir
    folder.mkdir(parents=True, exist_ok=False)
    qpy_file = folder / "submitted_circuits.qpy"
    with qpy_file.open("wb") as stream:
        qpy.dump(submitted, stream)
    record_path = folder / "dephasing_job.json"
    record = {
        "status": "submitting",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "backend": BACKEND,
        "physical_layout": LAYOUT,
        "reference_pilot_job_id": PILOT_JOB_ID,
        "transfer": TRANSFER,
        "requested_hold_ns": HOLD_NS,
        "hold_ticks": hold_ticks,
        "backend_dt_seconds": dt,
        "target_rz_duration_seconds": phase_duration,
        "random_seed": seed,
        "shots_per_pub": SHOTS_PER_PUB,
        "hardware_shots": total,
        "primary_bases": ["X", "Y"],
        "primary_alpha": ALPHA,
        "pairs": [asdict(pair) for pair in pairs],
        "compiled_circuit_audit": audit,
        "submitted_circuits_sha256": sha256(qpy_file.read_bytes()).hexdigest(),
        "sampler_options": options,
        "qiskit_version": version("qiskit"),
        "qiskit_ibm_runtime_version": version("qiskit-ibm-runtime"),
    }
    write_json(record_path, record)
    print(f"Submitting one IBM job with tag {tag}.", flush=True)
    try:
        job = sampler.run(submitted, shots=SHOTS_PER_PUB)
    except Exception:
        print(f"Check IBM Workloads for tag {tag} before retrying.", file=sys.stderr)
        raise
    job_id = job.job_id()
    print(f"IBM job ID {job_id}", flush=True)
    write_json(record_path, {**record, "status": "submitted", "job_id": job_id})


def collect(args: argparse.Namespace) -> None:
    folder = args.run_dir
    record_path = folder / "dephasing_job.json"
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if (record["backend"], record["physical_layout"], record["shots_per_pub"]) != (BACKEND, LAYOUT, SHOTS_PER_PUB):
        raise ValueError("The job record differs from the prespecified design.")
    pairs = make_pairs(record["random_seed"])
    if record["pairs"] != [asdict(pair) for pair in pairs]:
        raise ValueError("The recorded phase assignments differ from the saved randomization.")
    if record["primary_bases"] != ["X", "Y"] or record["primary_alpha"] != ALPHA:
        raise ValueError("The saved primary analysis has changed.")
    if sha256((folder / "submitted_circuits.qpy").read_bytes()).hexdigest() != record["submitted_circuits_sha256"]:
        raise ValueError("The compiled circuit archive differs from the saved job record.")

    saved_id = record.get("job_id")
    tag = record["sampler_options"]["environment"]["job_tags"][0]
    if args.job_id and saved_id and args.job_id != saved_id:
        raise ValueError(f"The supplied job ID differs from the saved job ID {saved_id}.")
    job_id = saved_id or args.job_id
    if not job_id:
        raise ValueError(f"Find the job with tag {tag} in IBM Workloads, then collect with --job-id.")
    raw_file = folder / "dephasing_bitstrings.json"
    if raw_file.is_file():
        raw = json.loads(raw_file.read_text(encoding="utf-8"))
        if raw["job_id"] != job_id:
            raise ValueError("The cached bitstrings are from a different IBM job.")
        bitstrings = raw["bitstrings_by_pub"]
    else:
        job = runtime_service(args.account).job(job_id)
        if job.backend().name != BACKEND or (not saved_id and tag not in (job.tags or [])):
            raise ValueError("The IBM job backend or recovery tag differs from the saved job record.")
        print(f"Collecting IBM job {job_id}.", flush=True)
        bitstrings = [pub.data.readout.get_bitstrings() for pub in job.result(timeout=args.timeout)]
    summary = analyze(pairs, bitstrings)
    if summary["hardware_shots"] != record["hardware_shots"]:
        raise ValueError("The measured shot total differs from the saved plan.")
    if not raw_file.is_file():
        write_json(raw_file, {"job_id": job_id, "bitstrings_by_pub": bitstrings})
    if not saved_id:
        write_json(record_path, {**record, "status": "submitted", "job_id": job_id})
    output = folder / "dephasing_summary.json"
    write_json(output, {"job_id": job_id, **summary})

    for basis, row in summary["by_basis"].items():
        print(f"{basis}{basis}  I {row['phase_0_pass_rate']:.2%}   Z {row['phase_pi_pass_rate']:.2%}"
              f"   Dephased {row['dephased_pass_rate']:.2%}")
    contrast = summary["uniform_witness"]["phase_0_minus_dephased"]
    p_value = summary["transverse_primary_test"]["one_sided_p_value"]
    print(f"Uniform witness difference {100 * contrast:+.2f} percentage points (I minus dephased).")
    print(f"Transverse phase contrast, exact paired p = {p_value:.6g}.")
    print(f"Summary saved in {output}.")


def smoke(_args: argparse.Namespace) -> None:
    from qiskit.quantum_info import Statevector

    for basis, mask in product("XYZ", MASKS):
        circuit = witness_circuit(basis, mask, 0)
        shifted = with_memory_phase(circuit, M)
        expected_raw_parity = int(basis == "Y") ^ (mask.count("1") % 2)
        for phase, variant in enumerate((circuit, shifted)):
            state = Statevector.from_instruction(variant.remove_final_measurements(inplace=False))
            probabilities = state.probabilities(qargs=[R, O])
            observed = sum(p for i, p in enumerate(probabilities) if i.bit_count() % 2 == expected_raw_parity)
            correlation = TRANSFER**2 if basis == "Z" else (-1)**phase * TRANSFER
            expected = (1 + correlation) / 2
            if abs(observed - expected) > 1e-12:
                raise RuntimeError(f"Ideal phase check failed for {variant.name}. Expected {expected}, got {observed}.")
    print("Ideal check passed for all phases, bases, and readout masks.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    smoke_parser = modes.add_parser("smoke", help="Check ideal outcomes locally")
    smoke_parser.set_defaults(run=smoke)
    submission = modes.add_parser("submit", help="Compile and submit one matched job")
    submission.add_argument("--dry-run", action="store_true", help="Check compilation with the live target")
    submission.set_defaults(run=submit)
    collection = modes.add_parser("collect", help="Fetch and score the submitted job")
    collection.add_argument("--timeout", type=int, default=900, help="Seconds to wait for the IBM job")
    collection.add_argument("--job-id", help="Recover an IBM job using the saved tag")
    collection.set_defaults(run=collect)
    for command in (submission, collection):
        command.add_argument("--account", default=ACCOUNT, help="Name of the saved IBM Quantum account")
        command.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = parser.parse_args()
    if args.mode == "collect" and args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        args.run(args)
    except ImportError as exc:
        raise SystemExit(f"Missing {exc.name}. Activate the environment used for the Marrakesh pilot.") from exc
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
