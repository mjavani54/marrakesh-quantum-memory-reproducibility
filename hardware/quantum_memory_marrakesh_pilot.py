#!/usr/bin/env python3
"""Run the Marrakesh pilot with equal IBM shot counts and 4,500 scored trials."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
from itertools import product
import json
from math import asin, isfinite, lcm, sqrt
from pathlib import Path
import random
import secrets
import sys
from tempfile import NamedTemporaryFile


ROOT = Path(__file__).resolve().parent
DEFAULT_RUN_DIR = Path("marrakesh_pilot_run_v2")
BACKEND = "ibm_marrakesh"
ACCOUNT = "quantum-memory-open"
LAYOUT = {"R": 0, "S": 1, "M": 2, "O": 3}
R, S, M, O = range(4)
CALIBRATION_SHOTS, WITNESS_SHOTS = 1500, 3000
PILOT_SEED = 315134340374578726192677883852325799560
SHOTS_PER_BLOCK = 134
TRANSFER, HOLD_NS = 0.65, 1000.0
ALPHA_UPPER = 0.049869609194357324
PARITY_FLIP_ESTIMATE = 0.0178
TABLE_NAME = "qualified_rejection_thresholds.csv"
TABLE_SHA256 = "65fa19dc29859ddd2d3a04b62385ff6b72c8061c8382c59493a65711886c9f71"
READOUT_JOB_ID = "dcb0smco36ts73d4umk0"
START_HOLD, END_HOLD = "start_hold", "end_hold"


@dataclass(frozen=True)
class Variant:
    group: str
    setting: str
    mask: str
    shots: int

    @property
    def name(self) -> str:
        return f"{self.group}_{self.setting}_{self.mask}"


@dataclass(frozen=True)
class ShotBlock:
    variant_index: int
    scored_shots: int


def draw_variants(seed: int) -> list[Variant]:
    rng = random.Random(seed)
    variants = []
    for group, shots, settings, masks in (
        ("calibration", CALIBRATION_SHOTS, "01", ("0", "1")),
        ("witness", WITNESS_SHOTS, "XYZ", ("00", "01", "10", "11")),
    ):
        choices = tuple(product(settings, masks))
        counts = Counter(rng.choice(choices) for _ in range(shots))
        variants.extend(
            Variant(group, setting, mask, count)
            for (setting, mask), count in sorted(counts.items())
        )
    # Group identical circuits after the independent per-shot draws.
    rng.shuffle(variants)
    return variants


def make_blocks(variants: list[Variant], seed: int) -> list[ShotBlock]:
    blocks = [
        ShotBlock(index, min(SHOTS_PER_BLOCK, variant.shots - first))
        for index, variant in enumerate(variants)
        for first in range(0, variant.shots, SHOTS_PER_BLOCK)
    ]
    random.Random(seed + 1).shuffle(blocks)
    return blocks


def load_table(path: Path) -> tuple[bytes, list[int]]:
    payload = path.read_bytes()
    if sha256(payload).hexdigest() != TABLE_SHA256:
        raise ValueError(f"{path} differs from the frozen Marrakesh cutoff table.")
    rows = list(csv.DictReader(StringIO(payload.decode("utf-8"))))
    counts = [int(row["calibration_outcome_1_count"]) for row in rows]
    cutoffs = [int(row["minimum_witness_passes_to_reject"]) for row in rows]
    if counts != list(range(CALIBRATION_SHOTS + 1)) or cutoffs != sorted(cutoffs):
        raise ValueError("The frozen cutoff table has unexpected rows.")
    return payload, cutoffs


def circuit_for(variant: Variant, hold_ticks: int):
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.library import XXPlusYYGate

    measured = (O,) if variant.group == "calibration" else (R, O)
    circuit = QuantumCircuit(
        QuantumRegister(4, "q"), ClassicalRegister(len(measured), "readout"), name=variant.name,
    )
    angle = asin(sqrt(TRANSFER))
    if variant.group == "calibration":
        if variant.setting == "1":
            circuit.x(S)
    else:
        circuit.h(R)
        circuit.cx(R, S)
        circuit.append(XXPlusYYGate(2 * angle), [S, M])

    circuit.barrier(label=START_HOLD)
    if hold_ticks:
        circuit.delay(hold_ticks, range(4), unit="dt")
    circuit.barrier(label=END_HOLD)

    if variant.group == "witness":
        circuit.append(XXPlusYYGate(-2 * angle), [O, M])
        for qubit in measured:
            if variant.setting == "Y":
                circuit.sdg(qubit)
            if variant.setting in "XY":
                circuit.h(qubit)
    for qubit, mask in zip(measured, variant.mask):
        if mask == "1":
            circuit.x(qubit)
    circuit.barrier(*measured)
    circuit.measure(measured, range(len(measured)))
    return circuit


def audit_compiled(circuit, variant: Variant, hold_ticks: int) -> dict:
    physical = set(LAYOUT.values())
    qubit_r, qubit_s, qubit_m, qubit_o = LAYOUT.values()
    is_witness = variant.group == "witness"
    allowed_before = {qubit_r, qubit_s, qubit_m} if is_witness else {qubit_s}
    allowed_after = {qubit_r, qubit_m, qubit_o} if is_witness else {qubit_o}
    before_edges = {frozenset((qubit_r, qubit_s)), frozenset((qubit_s, qubit_m))} if is_witness else set()
    after_edges = {frozenset((qubit_m, qubit_o))} if is_witness else set()
    seen_before, seen_after = set(), set()
    measurement_map, delays = {}, {}
    stage = "before"
    for instruction in circuit.data:
        op = instruction.operation
        qubits = tuple(circuit.find_bit(bit).index for bit in instruction.qubits)
        if set(qubits) - physical:
            raise ValueError(f"{variant.name} touches qubits outside the qualified layout.")
        if op.name == "barrier":
            if op.label == START_HOLD and stage == "before" and set(qubits) == physical:
                stage = "hold"
            elif op.label == END_HOLD and stage == "hold" and set(qubits) == physical:
                stage = "after"
            continue
        if stage == "hold":
            if op.name != "delay" or op.unit != "dt" or len(qubits) != 1:
                raise ValueError(f"{variant.name} contains an unexpected instruction during the hold.")
            delays[qubits[0]] = delays.get(qubits[0], 0) + op.duration
            continue
        allowed = allowed_before if stage == "before" else allowed_after
        if op.name != "delay" and set(qubits) - allowed:
            raise ValueError(f"{variant.name} uses an unexpected qubit {stage} the hold.")
        if op.name == "measure":
            bit = circuit.find_bit(instruction.clbits[0]).index
            if stage != "after" or bit in measurement_map:
                raise ValueError(f"{variant.name} contains an unexpected measurement.")
            measurement_map[bit] = qubits[0]
        if len(qubits) >= 2:
            seen = seen_before if stage == "before" else seen_after
            seen.add(frozenset(qubits))

    expected_measurement = {0: qubit_r, 1: qubit_o} if is_witness else {0: qubit_o}
    expected_delays = {qubit: hold_ticks for qubit in physical}
    if stage != "after" or delays != expected_delays or measurement_map != expected_measurement:
        raise ValueError(f"{variant.name} has a changed hold or measurement map.")
    if (seen_before, seen_after) != (before_edges, after_edges):
        raise ValueError(f"{variant.name} has an unexpected pair of interacting qubits.")
    return {"measurements": measurement_map, "native_operations": dict(circuit.count_ops())}


def prepare_hardware(backend, variants: list[Variant]):
    from qiskit.transpiler import generate_preset_pass_manager

    coupling = backend.coupling_map
    chain = tuple(LAYOUT.values())
    expected_edges = {frozenset(edge) for edge in zip(chain, chain[1:])}
    if coupling is None or not expected_edges <= {frozenset(edge) for edge in coupling.get_edges()}:
        raise ValueError(f"{BACKEND} does not provide the qualified R-S-M-O chain on qubits 0,1,2,3.")
    dt = backend.dt
    if dt is None or not isfinite(dt) or dt <= 0:
        raise ValueError(f"{BACKEND} did not report a usable hardware clock period.")
    target = backend.target
    step = lcm(target.granularity, target.pulse_alignment, target.acquire_alignment)
    hold_ticks = max(1, round(HOLD_NS * 1e-9 / (dt * step))) * step
    manager = generate_preset_pass_manager(
        backend=backend, optimization_level=0, initial_layout=list(LAYOUT.values()),
        routing_method="none", seed_transpiler=0,
    )
    circuits, audit = [], {}
    for variant in variants:
        compiled = manager.run(circuit_for(variant, hold_ticks))
        audit[variant.name] = audit_compiled(compiled, variant, hold_ticks)
        circuits.append(compiled)
    return circuits, audit, hold_ticks, dt


def scored_bitstrings(
    variants: list[Variant], blocks: list[ShotBlock], bitstrings_by_block: list[list[str]],
) -> dict[str, list[str]]:
    if len(bitstrings_by_block) != len(blocks):
        raise ValueError(f"Expected {len(blocks)} circuit results, received {len(bitstrings_by_block)}.")
    results = {variant.name: [] for variant in variants}
    for index, (block, bitstrings) in enumerate(zip(blocks, bitstrings_by_block)):
        if len(bitstrings) != SHOTS_PER_BLOCK:
            raise ValueError(f"Block {index} returned {len(bitstrings)} shots, expected {SHOTS_PER_BLOCK}.")
        # The prefix length was written to the manifest before any shots ran.
        results[variants[block.variant_index].name].extend(bitstrings[:block.scored_shots])
    return results


def analyze(variants: list[Variant], bitstrings: dict[str, list[str]], cutoffs: list[int]) -> dict:
    if set(bitstrings) != {variant.name for variant in variants}:
        raise ValueError("The result is missing circuit variants or includes extra variants.")
    calibration = {setting: {"shots": 0, "ones": 0} for setting in "01"}
    witness = {setting: {"shots": 0, "passes": 0} for setting in "XYZ"}
    for variant in variants:
        shots = bitstrings[variant.name]
        if len(shots) != variant.shots or any(
            len(shot) != len(variant.mask) or set(shot) - {"0", "1"} for shot in shots
        ):
            raise ValueError(f"Invalid bitstrings or shot count for {variant.name}.")
        mask_parity = variant.mask.count("1") % 2
        ones = sum((shot.count("1") % 2) ^ mask_parity for shot in shots)
        if variant.group == "calibration":
            row = calibration[variant.setting]
            row["ones"] += ones
        else:
            row = witness[variant.setting]
            row["passes"] += ones if variant.setting == "Y" else len(shots) - ones
        row["shots"] += len(shots)

    if sum(row["shots"] for row in calibration.values()) != CALIBRATION_SHOTS:
        raise ValueError("Calibration has an unexpected shot total.")
    if sum(row["shots"] for row in witness.values()) != WITNESS_SHOTS:
        raise ValueError("Witness has an unexpected shot total.")
    k_cal = sum(row["ones"] for row in calibration.values())
    k_wit = sum(row["passes"] for row in witness.values())
    cutoff = cutoffs[k_cal]
    rate = k_wit / WITNESS_SHOTS
    corrected_rate = (rate - PARITY_FLIP_ESTIMATE) / (1 - 2 * PARITY_FLIP_ESTIMATE)
    return {
        "calibration_ones": k_cal,
        "calibration_shots": CALIBRATION_SHOTS,
        "calibration_by_prepared_state": calibration,
        "witness_passes": k_wit,
        "witness_shots": WITNESS_SHOTS,
        "witness_by_basis": witness,
        "witness_pass_fraction": rate,
        "readout_corrected_bell_fidelity_point_estimate": (3 * corrected_rate - 1) / 2,
        "minimum_witness_passes_to_reject": cutoff,
        "passes_minus_cutoff": k_wit - cutoff,
        "rejects_local_model_null": k_wit >= cutoff,
        "modeled_false_positive_upper_bound": ALPHA_UPPER,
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

    table, _ = load_table(ROOT / TABLE_NAME)
    if not args.dry_run and args.run_dir.exists():
        raise FileExistsError(f"{args.run_dir} already exists. Use collect to recover a submitted job.")
    seed = PILOT_SEED
    variants = draw_variants(seed)
    blocks = make_blocks(variants, seed)
    backend = runtime_service(args.account).backend(BACKEND)
    circuits, audit, hold_ticks, dt = prepare_hardware(backend, variants)
    submitted_circuits = [circuits[block.variant_index] for block in blocks]
    hardware_shots = len(blocks) * SHOTS_PER_BLOCK
    print(f"{BACKEND} layout R,S,M,O = 0,1,2,3. Hold {hold_ticks * dt * 1e9:.2f} ns.")
    print(f"Verified {len(variants)} circuit variants in {len(blocks)} blocks at {SHOTS_PER_BLOCK} shots each.")
    print(f"Hardware shots {hardware_shots:,}. Scored shots {CALIBRATION_SHOTS + WITNESS_SHOTS:,}.")
    tag = f"quantum-memory-pilot-v2-{secrets.token_hex(12)}"
    options = {
        "twirling": {"enable_gates": False, "enable_measure": False},
        "dynamical_decoupling": {"enable": False},
        "execution": {"init_qubits": True, "meas_type": "classified"},
        "environment": {"job_tags": [tag]},
    }
    # Use the server-side primitive so a subsequent process can retrieve the
    # Sampler result directly by job ID.
    sampler = SamplerV2(mode=backend, options=options)
    if args.dry_run:
        print("Backend compilation and Sampler setup complete. QPU shots used: 0.")
        return

    folder = args.run_dir
    folder.mkdir(parents=True, exist_ok=False)
    (folder / TABLE_NAME).write_bytes(table)
    circuit_file = folder / "submitted_circuits.qpy"
    with circuit_file.open("wb") as handle:
        qpy.dump(submitted_circuits, handle)
    job_file = folder / "pilot_job.json"
    record = {
        "status": "submitting",
        "format_version": 2,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "backend": BACKEND,
        "physical_layout": LAYOUT,
        "readout_controls_job_id": READOUT_JOB_ID,
        "cutoff_table_sha256": TABLE_SHA256,
        "compiled_circuits_sha256": sha256(circuit_file.read_bytes()).hexdigest(),
        "transfer": TRANSFER,
        "hold_ticks": hold_ticks,
        "backend_dt_seconds": dt,
        "random_seed": seed,
        "retry_of_job_tag": f"quantum-memory-pilot-{seed:032x}",
        "sampler_options": options,
        "sampler_implementation": "qiskit_ibm_runtime.server_side.sampler.SamplerV2",
        "qiskit_version": version("qiskit"),
        "qiskit_ibm_runtime_version": version("qiskit-ibm-runtime"),
        "variants": [asdict(variant) for variant in variants],
        "shots_per_block": SHOTS_PER_BLOCK,
        "hardware_shots": hardware_shots,
        "shot_blocks": [asdict(block) for block in blocks],
        "compiled_circuit_audit": audit,
    }
    write_json(job_file, record)
    print(f"Submitting one job. IBM job tag {tag}.", flush=True)
    try:
        job = sampler.run(submitted_circuits, shots=SHOTS_PER_BLOCK)
    except Exception:
        print(f"Check the IBM job list for tag {tag} before retrying.", file=sys.stderr)
        raise
    job_id = job.job_id()
    print(f"IBM job ID {job_id}", flush=True)
    write_json(job_file, {**record, "job_id": job_id, "status": "submitted"})
    print(f"Job record saved in {job_file}")


def collect(args: argparse.Namespace) -> None:
    folder = args.run_dir
    _, cutoffs = load_table(folder / TABLE_NAME)
    record = json.loads((folder / "pilot_job.json").read_text(encoding="utf-8"))
    if record.get("format_version") != 2:
        raise ValueError("Use the v2 run directory created by this version of submit.")
    if (record["backend"], record["physical_layout"], record["cutoff_table_sha256"]) != (
        BACKEND, LAYOUT, TABLE_SHA256,
    ):
        raise ValueError("The job record does not match the qualified backend, layout, and cutoff table.")
    variants = [Variant(**variant) for variant in record["variants"]]
    if record["random_seed"] != PILOT_SEED or variants != draw_variants(PILOT_SEED):
        raise ValueError("The saved circuit allocation does not match the original random draw.")
    blocks = [ShotBlock(**block) for block in record["shot_blocks"]]
    if (
        blocks != make_blocks(variants, PILOT_SEED)
        or record["shots_per_block"] != SHOTS_PER_BLOCK
        or record["hardware_shots"] != len(blocks) * SHOTS_PER_BLOCK
    ):
        raise ValueError("The saved block allocation differs from the one fixed before submission.")
    job_id = record.get("job_id")
    if args.job_id and job_id and args.job_id != job_id:
        raise ValueError(f"The supplied job ID differs from the recorded job ID {job_id}.")
    job_id = job_id or args.job_id
    if not job_id:
        tag = record["sampler_options"]["environment"]["job_tags"][0]
        raise ValueError(f"Find the job with tag {tag} in IBM Quantum, then collect with --job-id.")

    raw_file = folder / "pilot_bitstrings.json"
    if raw_file.is_file():
        raw = json.loads(raw_file.read_text(encoding="utf-8"))
        if raw["job_id"] != job_id:
            raise ValueError("The cached bitstrings are from a different IBM job.")
        bitstrings_by_block = raw["bitstrings_by_block"]
    else:
        job = runtime_service(args.account).job(job_id)
        if job.backend().name != BACKEND:
            raise ValueError(f"Job {job_id} was not submitted to {BACKEND}.")
        if args.job_id and not record.get("job_id"):
            tag = record["sampler_options"]["environment"]["job_tags"][0]
            if tag not in (job.tags or []):
                raise ValueError(f"The recovered job does not carry the recorded tag {tag}.")
        print(f"Collecting IBM job {job_id}. This can be rerun if the job is still queued.", flush=True)
        result = job.result(timeout=args.timeout)
        bitstrings_by_block = [pub.data.readout.get_bitstrings() for pub in result]
    results = scored_bitstrings(variants, blocks, bitstrings_by_block)
    summary = analyze(variants, results, cutoffs)
    summary["hardware_shots"] = record["hardware_shots"]
    summary["padding_shots"] = record["hardware_shots"] - CALIBRATION_SHOTS - WITNESS_SHOTS
    if not raw_file.is_file():
        write_json(raw_file, {"job_id": job_id, "bitstrings_by_block": bitstrings_by_block})
    if not record.get("job_id"):
        write_json(folder / "pilot_job.json", {**record, "job_id": job_id, "status": "submitted"})
    summary_path = folder / "pilot_summary.json"
    write_json(summary_path, {"job_id": job_id, **summary})
    print_summary(summary)
    print(f"Summary saved in {summary_path}")


def print_summary(summary: dict) -> None:
    print(f"Calibration ones {summary['calibration_ones']:,} / {CALIBRATION_SHOTS:,}")
    print(f"Witness passes {summary['witness_passes']:,} / {WITNESS_SHOTS:,}")
    print(f"Frozen cutoff {summary['minimum_witness_passes_to_reject']:,} passes")
    verdict = "rejected" if summary["rejects_local_model_null"] else "not rejected"
    print(f"Local-bypass classical null {verdict} under the pilot assumptions.")


def smoke(_args: argparse.Namespace) -> None:
    from qiskit.primitives import StatevectorSampler
    from qiskit.quantum_info import Statevector

    _, cutoffs = load_table(ROOT / TABLE_NAME)
    variants = draw_variants(PILOT_SEED)
    blocks = make_blocks(variants, PILOT_SEED)
    circuits = [circuit_for(variant, 0) for variant in variants]
    for variant, circuit in zip(variants, circuits):
        measured = [O] if variant.group == "calibration" else [R, O]
        state = Statevector.from_instruction(circuit.remove_final_measurements(inplace=False))
        probabilities = state.probabilities(qargs=measured)
        mask_parity = variant.mask.count("1") % 2
        expected_parity = int(variant.setting == "Y")
        score = sum(
            p for i, p in enumerate(probabilities)
            if ((i.bit_count() % 2) ^ mask_parity) == expected_parity
        )
        expected = 1.0 if variant.group == "calibration" else (
            1 + (TRANSFER**2 if variant.setting == "Z" else TRANSFER)
        ) / 2
        if abs(score - expected) > 1e-12:
            raise RuntimeError(f"Ideal probability check failed for {variant.name}: {score} vs {expected}.")
    result = StatevectorSampler(seed=2485).run(
        [circuits[block.variant_index] for block in blocks], shots=SHOTS_PER_BLOCK,
    ).result()
    bitstrings_by_block = [pub.data.readout.get_bitstrings() for pub in result]
    summary = analyze(variants, scored_bitstrings(variants, blocks, bitstrings_by_block), cutoffs)
    if summary["calibration_ones"] != 0 or not summary["rejects_local_model_null"]:
        raise RuntimeError("The ideal end-to-end pilot smoke check failed.")
    print("Ideal simulation passed for all circuit variants and both shot totals.")
    print(f"Analytic ideal Bell fidelity {(1 + TRANSFER)**2 / 4:.6f}. No QPU job was submitted.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    smoke_parser = modes.add_parser("smoke", help="Check the ideal circuits locally")
    smoke_parser.set_defaults(run=smoke)
    submit_parser = modes.add_parser("submit", help="Compile and submit one job for the 4,500-trial pilot")
    submit_parser.add_argument("--dry-run", action="store_true", help="Compile with the live target only")
    submit_parser.set_defaults(run=submit)
    collect_parser = modes.add_parser("collect", help="Download and score the saved IBM job")
    collect_parser.add_argument("--timeout", type=int, default=900, help="Seconds to wait for the IBM job")
    collect_parser.add_argument("--job-id", help="Recover the previously submitted job using its saved tag")
    collect_parser.set_defaults(run=collect)
    for command in (submit_parser, collect_parser):
        command.add_argument("--account", default=ACCOUNT, help="Name of the saved IBM Quantum account")
        command.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args = parser.parse_args()
    if args.mode == "collect" and args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        args.run(args)
    except ImportError as exc:
        raise SystemExit(f"Missing dependency {exc.name}. Use the Qiskit environment from the readout run.") from exc
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
