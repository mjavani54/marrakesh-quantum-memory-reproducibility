#!/usr/bin/env python3
"""Measure the residual late-phase response after driven memory dephasing."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from math import lcm, log, pi, sqrt
from pathlib import Path
import random
import secrets
import sys
from tempfile import NamedTemporaryFile

from marrakesh_circuits import (
    BACKEND, HOLD_NS, LAYOUT, M, MASKS, O, R, START_HOLD, TRANSFER,
    audit_compiled, instruction_signature, prepare_hardware, with_memory_phase, witness_circuit,
)


ACCOUNT = "quantum-memory-open"
RUN_DIR = Path("marrakesh_retrieval_control_run")
PREVIOUS_JOB = "dcbf6dco36ts73d5k000"
PREPARATIONS = ("original", "early_identity", "early_z")
CONDITIONS = tuple(product(PREPARATIONS, (0, 1)))
ROUNDS, SHOTS_PER_PUB = 4, 64
PULSE_GAP_NS = 32.0
CONFIDENCE = 0.95


@dataclass(frozen=True)
class Block:
    round: int
    basis: str
    mask: str
    order: tuple[int, ...]

    def record(self) -> dict:
        return {**asdict(self), "order": list(self.order)}


def schedule(seed: int) -> list[Block]:
    rng = random.Random(seed)
    blocks = []
    for rnd in range(1, ROUNDS + 1):
        settings = list(product("XYZ", MASKS))
        rng.shuffle(settings)
        for basis, mask in settings:
            order = tuple(rng.sample(range(len(CONDITIONS)), len(CONDITIONS)))
            blocks.append(Block(rnd, basis, mask, order))
    return blocks


def with_early_pulses(circuit, preparation: str, gap_ticks: int):
    from qiskit.circuit import Barrier, CircuitInstruction, Delay
    from qiskit.circuit.library import RZGate, XGate

    hold_markers = [i for i, inst in enumerate(circuit.data)
                    if inst.operation.name == "barrier" and inst.operation.label == START_HOLD]
    if len(hold_markers) != 1:
        raise ValueError(f"Expected one start-of-hold barrier in {circuit.name}.")
    pos = hold_markers[0]
    changed = circuit.copy(name=f"{circuit.name}_{preparation}")
    memory = (changed.qubits[M],)
    all_roles = tuple(changed.qubits[q] for q in LAYOUT.values())
    pulses = [CircuitInstruction(Barrier(4, label="before_early_pulses"), all_roles, ()),
              CircuitInstruction(XGate(), memory, ())]
    # X; RZ(a); X; RZ(-a) implements RZ(-2a). The frame shifts sum to zero.
    angle = -pi / 2 if preparation == "early_z" else 0.0
    if angle:
        pulses.append(CircuitInstruction(RZGate(angle), memory, ()))
    if gap_ticks:
        pulses.append(CircuitInstruction(Delay(gap_ticks, unit="dt"), memory, ()))
    # Keep the driven pulses in distinct barrier regions, including in the I arm.
    pulses.extend((CircuitInstruction(Barrier(1, label="between_early_pulses"), memory, ()),
                   CircuitInstruction(XGate(), memory, ())))
    if angle:
        pulses.append(CircuitInstruction(RZGate(-angle), memory, ()))
    for offset, inst in enumerate(pulses):
        changed.data.insert(pos + offset, inst)
    original = [instruction_signature(circuit, inst) for inst in circuit.data]
    added = [instruction_signature(changed, inst) for inst in changed.data]
    expected = [instruction_signature(changed, inst) for inst in pulses]
    if added != original[:pos] + expected + original[pos:]:
        raise ValueError(f"The early pulse modification changed unrelated instructions in {circuit.name}.")
    return changed


def compile_experiment(backend):
    baseline, audit, hold_ticks, dt, phase_duration = prepare_hardware(backend)
    target = backend.target
    if not target.instruction_supported(operation_name="x", qargs=(M,)):
        raise ValueError("The hardware control needs a driven native X on physical memory qubit 2.")
    x_properties = target["x"].get((M,))
    x_duration = None if x_properties is None else x_properties.duration
    if x_duration is not None and x_duration <= 0:
        raise ValueError("The target reports a zero-duration X on M. This control requires driven pulses.")
    for angle in (-pi / 2, pi / 2):
        if not target.instruction_supported(operation_name="rz", qargs=(M,), parameters=[angle]):
            raise ValueError("The target must allow both canceling frame shifts on the memory qubit.")
    step = lcm(target.granularity, target.pulse_alignment, target.acquire_alignment)
    gap_ticks = max(1, round(PULSE_GAP_NS * 1e-9 / (dt * step))) * step
    circuits = {}
    for (basis, mask), pair in baseline.items():
        for prep, phase in CONDITIONS:
            circuit = pair[phase]
            if prep != "original":
                circuit = with_early_pulses(circuit, prep, gap_ticks)
                audit[circuit.name] = audit_compiled(circuit, hold_ticks)
            circuits[basis, mask, prep, phase] = circuit
    timing = {"hold_ticks": hold_ticks, "early_pulse_gap_ticks": gap_ticks,
              "backend_dt_seconds": dt, "target_rz_duration_seconds": phase_duration,
              "target_x_duration_seconds": x_duration}
    return circuits, audit, timing


def count_passes(bitstrings: list[str], basis: str, mask: str) -> int:
    if len(bitstrings) != SHOTS_PER_PUB or any(shot not in ("00", "01", "10", "11") for shot in bitstrings):
        raise ValueError(f"Expected {SHOTS_PER_PUB} two-bit outcomes for {basis} with mask {mask}.")
    expected_raw_parity = int(basis == "Y") ^ (mask.count("1") % 2)
    return sum(shot.count("1") % 2 == expected_raw_parity for shot in bitstrings)


def summarize_rates(passes: list[int], shots: int) -> dict:
    output = {}
    for index, prep in enumerate(PREPARATIONS):
        late_zero, late_pi = passes[2 * index:2 * index + 2]
        output[prep] = {
            "shots_per_late_phase": shots,
            "late_0_passes": late_zero,
            "late_pi_passes": late_pi,
            "late_0_rate": late_zero / shots,
            "late_pi_rate": late_pi / shots,
            "late_phase_contrast": (late_zero - late_pi) / shots,
        }
    late_zero = (passes[2] + passes[4]) / (2 * shots)
    late_pi = (passes[3] + passes[5]) / (2 * shots)
    output["early_dephased"] = {
        "late_0_rate": late_zero, "late_pi_rate": late_pi, "late_phase_contrast": late_zero - late_pi,
    }
    return output


def simultaneous_intervals(rates: dict, shots: int) -> dict:
    # Hoeffding for a weighted sum of independent Bernoulli outcomes. The
    # ranges squared sum to 2/n for a two-arm contrast and 1/n for the average
    # of the two matched early-pulse contrasts. Bonferroni covers all three.
    log_tail = log(2 * 3 / (1 - CONFIDENCE))
    intervals = {}
    for prep in ("original", "early_identity", "early_dephased"):
        estimate = rates[prep]["late_phase_contrast"]
        squared_ranges = (1 if prep == "early_dephased" else 2) / shots
        radius = sqrt(log_tail * squared_ranges / 2)
        intervals[prep] = [max(-1.0, estimate - radius), min(1.0, estimate + radius)]
    residual_upper = max(abs(endpoint) for endpoint in intervals["early_dephased"])
    coherent_lower = intervals["early_identity"][0]
    return {
        "simultaneous_confidence": CONFIDENCE,
        "method": "independent_shot_hoeffding_bonferroni",
        "late_phase_contrast_intervals": intervals,
        "absolute_residual_upper_bound": residual_upper,
        "half_contrast_residual_upper_bound": residual_upper / 2,
        "residual_fraction_of_matched_identity_contrast_upper": (
            residual_upper / coherent_lower if coherent_lower > 0 else None
        ),
    }


def analyze(blocks: list[Block], raw: list[list[str]]) -> dict:
    count = len(CONDITIONS)
    if len(raw) != count * len(blocks):
        raise ValueError(f"Expected {count * len(blocks)} circuit results, received {len(raw)}.")
    passes = {basis: [0] * count for basis in "XYZ"}
    shots = Counter()
    block_counts = []
    for i, block in enumerate(blocks):
        scores = [0] * count
        for offset, condition in enumerate(block.order):
            scores[condition] = count_passes(raw[count * i + offset], block.basis, block.mask)
        for condition, score in enumerate(scores):
            passes[block.basis][condition] += score
        shots[block.basis] += SHOTS_PER_PUB
        block_counts.append({**block.record(), "passes_by_condition": scores})
    expected = ROUNDS * len(MASKS) * SHOTS_PER_PUB
    if any(shots[basis] != expected for basis in "XYZ"):
        raise ValueError("The matched basis and mask shot totals differ from the plan.")
    transverse_shots = shots["X"] + shots["Y"]
    transverse_passes = [x + y for x, y in zip(passes["X"], passes["Y"])]
    transverse = summarize_rates(transverse_passes, transverse_shots)
    return {
        "hardware_shots": count * sum(shots.values()),
        "condition_order": [list(condition) for condition in CONDITIONS],
        "primary_bases": ["X", "Y"],
        "transverse_rates": transverse,
        "transverse_bounds": simultaneous_intervals(transverse, transverse_shots),
        "by_basis": {basis: summarize_rates(passes[basis], shots[basis]) for basis in "XYZ"},
        "block_counts": block_counts,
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
    blocks = schedule(seed)
    backend = runtime_service(args.account).backend(BACKEND)
    circuits, audit, timing = compile_experiment(backend)
    submitted = []
    for block in blocks:
        for index in block.order:
            prep, phase = CONDITIONS[index]
            submitted.append(circuits[block.basis, block.mask, prep, phase])
    total = len(submitted) * SHOTS_PER_PUB
    tag = f"marrakesh-retrieval-control-{secrets.token_hex(10)}"
    options = {
        "twirling": {"enable_gates": False, "enable_measure": False},
        "dynamical_decoupling": {"enable": False},
        "execution": {"init_qubits": True, "meas_type": "classified"},
        "environment": {"job_tags": [tag]},
    }
    sampler = SamplerV2(mode=backend, options=options)
    dt_ns = timing["backend_dt_seconds"] * 1e9
    print(f"{BACKEND}, R,S,M,O = 0,1,2,3. Hold {timing['hold_ticks'] * dt_ns:.2f} ns."
          f" Early pulse gap {timing['early_pulse_gap_ticks'] * dt_ns:.2f} ns.")
    print(f"Verified {len(circuits)} circuit variants. {len(submitted)} PUBs at {SHOTS_PER_PUB} shots"
          f" for {total:,} hardware shots.")
    if args.dry_run:
        print("Local compilation and Sampler setup passed. QPU shots used: 0.")
        return

    folder = args.run_dir
    folder.mkdir(parents=True, exist_ok=False)
    qpy_file = folder / "submitted_circuits.qpy"
    with qpy_file.open("wb") as handle:
        qpy.dump(submitted, handle)
    job_file = folder / "retrieval_control_job.json"
    record = {
        "status": "submitting",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "backend": BACKEND,
        "physical_layout": LAYOUT,
        "previous_dephasing_job_id": PREVIOUS_JOB,
        "transfer": TRANSFER,
        "requested_hold_ns": HOLD_NS,
        **timing,
        "random_seed": seed,
        "shots_per_pub": SHOTS_PER_PUB,
        "hardware_shots": total,
        "condition_order": [list(condition) for condition in CONDITIONS],
        "blocks": [block.record() for block in blocks],
        "primary_bases": ["X", "Y"],
        "confidence": CONFIDENCE,
        "compiled_circuit_audit": audit,
        "submitted_circuits_sha256": sha256(qpy_file.read_bytes()).hexdigest(),
        "sampler_options": options,
        "qiskit_version": version("qiskit"),
        "qiskit_ibm_runtime_version": version("qiskit-ibm-runtime"),
    }
    write_json(job_file, record)
    print(f"Submitting one IBM job with tag {tag}.", flush=True)
    try:
        job = sampler.run(submitted, shots=SHOTS_PER_PUB)
    except Exception:
        print(f"Check IBM Workloads for tag {tag} before retrying.", file=sys.stderr)
        raise
    job_id = job.job_id()
    print(f"IBM job ID {job_id}", flush=True)
    write_json(job_file, {**record, "status": "submitted", "job_id": job_id})


def collect(args: argparse.Namespace) -> None:
    folder = args.run_dir
    job_file = folder / "retrieval_control_job.json"
    record = json.loads(job_file.read_text(encoding="utf-8"))
    if (record["backend"], record["physical_layout"], record["shots_per_pub"]) != (BACKEND, LAYOUT, SHOTS_PER_PUB):
        raise ValueError("The saved backend, layout, or shot count differs from the study design.")
    blocks = schedule(record["random_seed"])
    if record["blocks"] != [block.record() for block in blocks]:
        raise ValueError("The circuit assignments differ from the saved randomization.")
    if record["condition_order"] != [list(condition) for condition in CONDITIONS]:
        raise ValueError("The saved preparation or phase identifiers differ from the study design.")
    if record["primary_bases"] != ["X", "Y"] or record["confidence"] != CONFIDENCE:
        raise ValueError("The saved primary analysis differs from the study design.")
    if sha256((folder / "submitted_circuits.qpy").read_bytes()).hexdigest() != record["submitted_circuits_sha256"]:
        raise ValueError("The submitted circuit archive does not match the saved digest.")

    saved_id = record.get("job_id")
    tag = record["sampler_options"]["environment"]["job_tags"][0]
    if args.job_id and saved_id and args.job_id != saved_id:
        raise ValueError(f"The supplied job ID differs from the saved job ID {saved_id}.")
    job_id = saved_id or args.job_id
    if not job_id:
        raise ValueError(f"Find the IBM job with tag {tag}, then collect with --job-id.")
    raw_file = folder / "retrieval_control_bitstrings.json"
    if raw_file.is_file():
        raw = json.loads(raw_file.read_text(encoding="utf-8"))
        if raw["job_id"] != job_id:
            raise ValueError("The saved bitstrings are from a different IBM job.")
        bitstrings = raw["bitstrings_by_pub"]
    else:
        job = runtime_service(args.account).job(job_id)
        if job.backend().name != BACKEND or (not saved_id and tag not in (job.tags or [])):
            raise ValueError("The IBM backend or recovery tag differs from the saved job record.")
        print(f"Collecting IBM job {job_id}.", flush=True)
        bitstrings = [pub.data.readout.get_bitstrings() for pub in job.result(timeout=args.timeout)]
    result = analyze(blocks, bitstrings)
    if result["hardware_shots"] != record["hardware_shots"]:
        raise ValueError("The measured shot total differs from the submitted shot total.")
    if not raw_file.is_file():
        write_json(raw_file, {"job_id": job_id, "bitstrings_by_pub": bitstrings})
    if not saved_id:
        write_json(job_file, {**record, "status": "submitted", "job_id": job_id})
    output = folder / "retrieval_control_summary.json"
    write_json(output, {"job_id": job_id, **result})

    for prep, row in result["transverse_rates"].items():
        print(f"{prep:>15}   late I {row['late_0_rate']:.2%}   late Z {row['late_pi_rate']:.2%}"
              f"   contrast {100 * row['late_phase_contrast']:+.2f} percentage points")
    bounds = result["transverse_bounds"]
    low, high = bounds["late_phase_contrast_intervals"]["early_dephased"]
    print(f"Residual 95% simultaneous interval [{100*low:+.2f}, {100*high:+.2f}] percentage points.")
    print(f"Absolute residual upper bound {100*bounds['absolute_residual_upper_bound']:.2f} percentage points.")
    fraction = bounds["residual_fraction_of_matched_identity_contrast_upper"]
    if fraction is not None:
        print(f"Residual upper bound relative to matched coherent contrast {fraction:.2%}.")
    print(f"Summary saved in {output}.")


def smoke(_args: argparse.Namespace) -> None:
    from qiskit.quantum_info import Statevector

    for basis, mask in product("XYZ", MASKS):
        original = witness_circuit(basis, mask, 0)
        late = (original, with_memory_phase(original, M))
        expected_parity = int(basis == "Y") ^ (mask.count("1") % 2)
        for prep, phase in CONDITIONS:
            circuit = late[phase] if prep == "original" else with_early_pulses(late[phase], prep, 0)
            state = Statevector.from_instruction(circuit.remove_final_measurements(inplace=False))
            rates = state.probabilities(qargs=[R, O])
            observed = sum(p for i, p in enumerate(rates) if i.bit_count() % 2 == expected_parity)
            sign = (-1)**(phase + int(prep == "early_z"))
            expected = (1 + (TRANSFER**2 if basis == "Z" else sign * TRANSFER)) / 2
            if abs(observed - expected) > 1e-12:
                raise RuntimeError(f"Ideal check failed for {circuit.name}. Expected {expected}, got {observed}.")
    print("Ideal check passed for the original and driven phase controls in every basis and mask.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("smoke", help="Check ideal outcomes locally").set_defaults(run=smoke)
    submission = modes.add_parser("submit", help="Compile and submit one matched job")
    submission.add_argument("--dry-run", action="store_true", help="Check compilation with the live target")
    submission.set_defaults(run=submit)
    collection = modes.add_parser("collect", help="Fetch and score the submitted job")
    collection.add_argument("--timeout", type=int, default=900, help="Seconds to wait for the IBM job")
    collection.add_argument("--job-id", help="Recover a previously submitted job using its saved tag")
    collection.set_defaults(run=collect)
    for command in (submission, collection):
        command.add_argument("--account", default=ACCOUNT, help="Name of the saved IBM Quantum account")
        command.add_argument("--run-dir", type=Path, default=RUN_DIR)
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
