#!/usr/bin/env python3
"""Run the fixed confirmatory witness and retrieval controls in one IBM job."""

import argparse
from collections import Counter
from csv import DictReader
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from io import StringIO
from itertools import product
import json
from pathlib import Path
from random import Random
import secrets
import sys

from marrakesh_circuits import BACKEND, HOLD_NS, LAYOUT, MASKS, O, R, S, TRANSFER
from quantum_memory_marrakesh_retrieval_control import (
    ACCOUNT, CONDITIONS, ROUNDS, SHOTS_PER_PUB,
    analyze as score_retrieval, compile_experiment, runtime_service,
    schedule as retrieval_schedule, smoke as smoke_retrieval, write_json,
)


ROOT = Path(__file__).resolve().parent
RUN_DIR = Path("marrakesh_confirm_run")
TABLE = "confirmatory_cutoffs.csv"
CERTIFICATE = "cutoff_certificate.json"
TABLE_DIGEST = "c0d3a1dbf19964a35d84edb8e4bac84a5030073120af50076ad9bd62ebd52ab3"
WITNESS_SHOTS, BYPASS_SHOTS, READOUT_SHOTS = 3000, 1500, 512
READOUT_LIMIT = 31
READOUT_STATES = ("0", "1", "00", "01", "10", "11")
RESIDUAL_LIMIT, COHERENT_MIN = 0.05, 0.40
REFERENCE_JOBS = ["dcbem6o6hquc73a8vp6g", "dcbf6dco36ts73d5k000", "dcbfi7co36ts73d5keng"]


@dataclass(frozen=True)
class Pub:
    group: str
    setting: str
    mask: str = ""
    keep: int = SHOTS_PER_PUB
    phase_block: int = -1
    phase_slot: int = -1


def make_schedule(seed: int) -> tuple[list[Pub], list]:
    rng = Random(seed)
    phase_plan = retrieval_schedule(rng.getrandbits(128))
    ordinary = [Pub("readout", prepared) for prepared in READOUT_STATES
                for _ in range(READOUT_SHOTS // SHOTS_PER_PUB)]
    for group, shots, settings, masks in (
        ("bypass", BYPASS_SHOTS, "01", ("0", "1")),
        ("witness", WITNESS_SHOTS, "XYZ", MASKS),
    ):
        choices = list(product(settings, masks))
        draws = Counter(rng.choice(choices) for _ in range(shots))
        for (setting, mask), n in sorted(draws.items()):
            for offset in range(0, n, SHOTS_PER_PUB):
                ordinary.append(Pub(group, setting, mask, min(SHOTS_PER_PUB, n - offset)))
    rng.shuffle(ordinary)
    submitted = []
    for rnd in range(ROUNDS):
        packets = [[pub] for pub in ordinary[rnd::ROUNDS]]
        packets.extend(
            [Pub("retrieval", block.basis, block.mask, phase_block=i, phase_slot=slot)
             for slot in range(len(CONDITIONS))]
            for i, block in enumerate(phase_plan) if block.round == rnd + 1
        )
        rng.shuffle(packets)
        submitted.extend(pub for packet in packets for pub in packet)
    return submitted, phase_plan


def load_cutoffs(folder: Path) -> tuple[list[int], dict]:
    content = (folder / TABLE).read_bytes()
    digest = sha256(content).hexdigest()
    if digest != TABLE_DIGEST:
        raise ValueError("The cutoff table differs from the prespecified file.")
    cert = json.loads((folder / CERTIFICATE).read_text(encoding="utf-8"))
    if cert["cutoff_sha256"] != digest or not 0 < cert["combined_classical_size_upper"] <= 0.05:
        raise ValueError("The cutoff certificate is inconsistent with the plan.")
    rows = list(DictReader(StringIO(content.decode("utf-8"))))
    if [int(row["calibration_ones"]) for row in rows] != list(range(BYPASS_SHOTS+1)):
        raise ValueError("Expected a cutoff for each possible bypass count.")
    return [int(row["minimum_witness_passes"]) for row in rows], cert


def control_circuit(group: str, setting: str, mask: str, hold_ticks: int):
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister

    measured = (R,O) if group == "readout" and len(setting) == 2 else (O,)
    circuit = QuantumCircuit(QuantumRegister(4, "q"), ClassicalRegister(len(measured), "readout"),
                             name=f"{group}_{setting}_{mask}".rstrip("_"))
    if group == "bypass":
        if setting == "1":
            circuit.x(S)
        circuit.barrier()
        if hold_ticks:
            circuit.delay(hold_ticks, range(4), unit="dt")
        circuit.barrier()
        if mask == "1":
            circuit.x(O)
    else:
        for qubit, bit in zip(measured, setting):
            if bit == "1":
                circuit.x(qubit)
    circuit.barrier(*measured)
    circuit.measure(measured, range(len(measured)))
    physical_map = tuple(LAYOUT.values())
    return circuit, tuple(physical_map[qubit] for qubit in measured)


def compile_job(backend, plan: list[Pub], phase_plan: list):
    from qiskit.transpiler import generate_preset_pass_manager

    phase_circuits, audits, timing = compile_experiment(backend)
    manager = generate_preset_pass_manager(backend=backend, optimization_level=0,
                                           initial_layout=list(LAYOUT.values()), routing_method="none",
                                           seed_transpiler=0)
    controls = {}
    for key in sorted({(pub.group, pub.setting, pub.mask) for pub in plan if pub.group in {"readout", "bypass"}}):
        logical, measured = control_circuit(*key, timing["hold_ticks"])
        compiled = manager.run(logical)
        measurement_map, delays = {}, {}
        for inst in compiled.data:
            qubits = tuple(compiled.find_bit(bit).index for bit in inst.qubits)
            if set(qubits) - set(LAYOUT.values()) or (len(qubits) > 1 and inst.operation.name != "barrier"):
                raise ValueError(f"Unexpected interaction in {compiled.name}.")
            if inst.operation.name == "measure":
                measurement_map[compiled.find_bit(inst.clbits[0]).index] = qubits[0]
            elif inst.operation.name == "delay":
                delays[qubits[0]] = delays.get(qubits[0], 0) + inst.operation.duration
        expected_delays = dict.fromkeys(LAYOUT.values(), timing["hold_ticks"]) if key[0] == "bypass" else {}
        if measurement_map != dict(enumerate(measured)) or delays != expected_delays:
            raise ValueError(f"Changed layout or timing in {compiled.name}.")
        controls[key] = compiled
        audits[compiled.name] = {"measurements": measurement_map, "native_operations": dict(compiled.count_ops())}

    submitted = []
    for pub in plan:
        if pub.group == "retrieval":
            block = phase_plan[pub.phase_block]
            prep, phase = CONDITIONS[block.order[pub.phase_slot]]
            submitted.append(phase_circuits[pub.setting, pub.mask, prep, phase])
        elif pub.group == "witness":
            submitted.append(phase_circuits[pub.setting, pub.mask, "original", 0])
        else:
            submitted.append(controls[pub.group, pub.setting, pub.mask])
    return submitted, audits, timing


def score(plan: list[Pub], phase_plan: list, raw: list[list[str]], cutoffs: list[int], certificate: dict) -> dict:
    if len(raw) != len(plan):
        raise ValueError(f"Expected {len(plan)} circuit results, received {len(raw)}.")
    readout = {state: {"shots": 0, "errors": 0} for state in READOUT_STATES}
    shots, events = Counter(), Counter()
    phase_data = {}
    for pub, bitstrings in zip(plan, raw):
        width = len(pub.setting) if pub.group == "readout" else (1 if pub.group == "bypass" else 2)
        if len(bitstrings) != SHOTS_PER_PUB or any(len(shot) != width or set(shot) - {"0", "1"} for shot in bitstrings):
            raise ValueError(f"Unexpected shot count or bitstring for {pub.group} {pub.setting}.")
        if pub.group == "readout":
            expected = pub.setting.count("1") % 2
            readout[pub.setting]["shots"] += len(bitstrings)
            readout[pub.setting]["errors"] += sum(shot.count("1") % 2 != expected for shot in bitstrings)
        elif pub.group == "retrieval":
            phase_data[pub.phase_block, pub.phase_slot] = bitstrings
        else:
            decoded = [(shot.count("1") % 2) ^ (pub.mask.count("1") % 2) for shot in bitstrings[:pub.keep]]
            events[pub.group] += sum(bit == int(pub.group == "bypass" or pub.setting == "Y") for bit in decoded)
            shots[pub.group] += pub.keep
    if shots != {"bypass": BYPASS_SHOTS, "witness": WITNESS_SHOTS}:
        raise ValueError("Witness or bypass shot totals differ from the plan.")
    if {row["shots"] for row in readout.values()} != {READOUT_SHOTS}:
        raise ValueError("The readout control shot totals differ from the plan.")
    readout_ok = all(row["errors"] <= READOUT_LIMIT for row in readout.values())
    cutoff = cutoffs[events["bypass"]]
    witness_ok = events["witness"] >= cutoff
    recovery = score_retrieval(phase_plan, [phase_data[i,j] for i in range(len(phase_plan))
                                           for j in range(len(CONDITIONS))])
    bounds = recovery["transverse_bounds"]
    intervals = bounds["late_phase_contrast_intervals"]
    criteria = {
        "all_six_readout_checks_pass": readout_ok,
        "witness_reaches_frozen_cutoff": witness_ok,
        "original_transverse_contrast_lower_at_least_40_points": intervals["original"][0] >= COHERENT_MIN,
        "driven_identity_contrast_lower_at_least_40_points": intervals["early_identity"][0] >= COHERENT_MIN,
        "absolute_residual_upper_at_most_5_points": bounds["absolute_residual_upper_bound"] <= RESIDUAL_LIMIT,
    }
    return {
        "hardware_shots": len(plan)*SHOTS_PER_PUB,
        "scored_shots": sum(pub.keep for pub in plan),
        "readout_controls": readout,
        "witness": {
            "calibration_ones": events["bypass"], "calibration_shots": BYPASS_SHOTS,
            "witness_passes": events["witness"], "witness_shots": WITNESS_SHOTS,
            "cutoff": cutoff, "margin": events["witness"]-cutoff,
            "modeled_false_positive_upper": certificate["combined_classical_size_upper"],
            "rejects_local_bypass_null": readout_ok and witness_ok,
        },
        "retrieval_control": recovery,
        "criteria": criteria,
        "confirmation_criteria_met": all(criteria.values()),
    }


def submit(args: argparse.Namespace) -> None:
    from qiskit import qpy
    from qiskit_ibm_runtime.server_side.sampler import SamplerV2

    load_cutoffs(ROOT)
    if not args.dry_run and args.run_dir.exists():
        raise FileExistsError(f"{args.run_dir} already exists. Use collect for the recorded job.")
    seed = secrets.randbits(128)
    plan, phase_plan = make_schedule(seed)
    backend = runtime_service(args.account).backend(BACKEND)
    submitted, audits, timing = compile_job(backend, plan, phase_plan)
    tag = f"marrakesh-confirm-{secrets.token_hex(12)}"
    options = {
        "twirling": {"enable_gates": False, "enable_measure": False},
        "dynamical_decoupling": {"enable": False},
        "execution": {"init_qubits": True, "meas_type": "classified"},
        "environment": {"job_tags": [tag]},
    }
    sampler = SamplerV2(mode=backend, options=options)
    total = len(plan)*SHOTS_PER_PUB
    print(f"{BACKEND}, R,S,M,O = 0,1,2,3. {len(plan)} PUBs at {SHOTS_PER_PUB} shots.")
    print(f"{total:,} hardware shots, {sum(pub.keep for pub in plan):,} scored shots.")
    if args.dry_run:
        print("Live-target compilation and Sampler setup passed. QPU shots used: 0.")
        return

    folder = args.run_dir
    folder.mkdir(parents=True, exist_ok=False)
    for name in (TABLE, CERTIFICATE):
        (folder/name).write_bytes((ROOT/name).read_bytes())
    qpy_file = folder/"submitted_circuits.qpy"
    with qpy_file.open("wb") as handle:
        qpy.dump(submitted, handle)
    record_file = folder/"confirm_job.json"
    record = {
        "status": "submitting", "created_utc": datetime.now(timezone.utc).isoformat(),
        "backend": BACKEND, "physical_layout": LAYOUT, "reference_jobs": REFERENCE_JOBS,
        "transfer": TRANSFER, "requested_hold_ns": HOLD_NS, **timing,
        "random_seed": seed, "shots_per_pub": SHOTS_PER_PUB, "hardware_shots": total,
        "plan": [asdict(pub) for pub in plan], "retrieval_blocks": [block.record() for block in phase_plan],
        "thresholds": {"readout_max_errors_per_control": READOUT_LIMIT, "residual_max": RESIDUAL_LIMIT,
                       "coherent_min": COHERENT_MIN, "cutoff_sha256": TABLE_DIGEST},
        "submitted_circuits_sha256": sha256(qpy_file.read_bytes()).hexdigest(),
        "compiled_circuit_audit": audits, "sampler_options": options,
        "qiskit_version": version("qiskit"), "qiskit_ibm_runtime_version": version("qiskit-ibm-runtime"),
    }
    write_json(record_file, record)
    print(f"Submitting one IBM job with tag {tag}.", flush=True)
    try:
        job = sampler.run(submitted, shots=SHOTS_PER_PUB)
    except Exception:
        print(f"Check IBM Workloads for tag {tag} before retrying.", file=sys.stderr)
        raise
    job_id = job.job_id()
    print(f"IBM job ID {job_id}", flush=True)
    write_json(record_file, {**record, "status": "submitted", "job_id": job_id})


def collect(args: argparse.Namespace) -> None:
    folder = args.run_dir
    record_file = folder/"confirm_job.json"
    record = json.loads(record_file.read_text(encoding="utf-8"))
    cutoffs, cert = load_cutoffs(folder)
    if (record["backend"], record["physical_layout"], record["shots_per_pub"]) != (BACKEND, LAYOUT, SHOTS_PER_PUB):
        raise ValueError("The saved execution differs from the fixed backend, layout, or shot count.")
    if record["thresholds"] != {"readout_max_errors_per_control": READOUT_LIMIT, "residual_max": RESIDUAL_LIMIT,
                                "coherent_min": COHERENT_MIN, "cutoff_sha256": TABLE_DIGEST}:
        raise ValueError("The saved analysis thresholds differ from the protocol.")
    plan, phase_plan = make_schedule(record["random_seed"])
    if record["plan"] != [asdict(pub) for pub in plan] or record["retrieval_blocks"] != [b.record() for b in phase_plan]:
        raise ValueError("The saved circuit assignments differ from the fixed randomization.")
    if sha256((folder/"submitted_circuits.qpy").read_bytes()).hexdigest() != record["submitted_circuits_sha256"]:
        raise ValueError("The submitted circuits do not match the saved digest.")

    saved_id = record.get("job_id")
    tag = record["sampler_options"]["environment"]["job_tags"][0]
    if args.job_id and saved_id and args.job_id != saved_id:
        raise ValueError(f"The supplied job ID differs from the saved job ID {saved_id}.")
    job_id = saved_id or args.job_id
    if not job_id:
        raise ValueError(f"Find the IBM job with tag {tag}, then collect with --job-id.")
    raw_file = folder/"confirm_bitstrings.json"
    if raw_file.is_file():
        raw = json.loads(raw_file.read_text(encoding="utf-8"))
        if raw["job_id"] != job_id:
            raise ValueError("The saved bitstrings are from a different IBM job.")
        bitstrings = raw["bitstrings_by_pub"]
    else:
        job = runtime_service(args.account).job(job_id)
        if job.backend().name != BACKEND or (not saved_id and tag not in (job.tags or [])):
            raise ValueError("IBM job backend or recovery tag differs from the saved record.")
        print(f"Collecting IBM job {job_id}.", flush=True)
        bitstrings = [pub.data.readout.get_bitstrings() for pub in job.result(timeout=args.timeout)]
    result = score(plan, phase_plan, bitstrings, cutoffs, cert)
    if result["hardware_shots"] != record["hardware_shots"]:
        raise ValueError("The measured shot total differs from the submitted budget.")
    if not raw_file.exists():
        write_json(raw_file, {"job_id": job_id, "bitstrings_by_pub": bitstrings})
    if not saved_id:
        write_json(record_file, {**record, "status": "submitted", "job_id": job_id})
    report = folder/"confirm_summary.json"
    write_json(report, {"job_id":job_id, **result})
    for criterion, passed in result["criteria"].items():
        print(f"{'PASS' if passed else 'MISS'}  {criterion.replace('_', ' ')}")
    witness = result["witness"]
    residual = result["retrieval_control"]["transverse_bounds"]["absolute_residual_upper_bound"]
    print(f"Witness {witness['witness_passes']} / {WITNESS_SHOTS}; cutoff {witness['cutoff']}.")
    print(f"Run-average absolute residual upper bound {100*residual:.2f} percentage points.")
    print(f"All confirmation criteria met {result['confirmation_criteria_met']}. Summary saved in {report}.")


def smoke(args: argparse.Namespace) -> None:
    from qiskit.quantum_info import Statevector

    load_cutoffs(ROOT)
    smoke_retrieval(args)
    checks = [("readout", state, "") for state in READOUT_STATES]
    checks.extend(("bypass", state, mask) for state, mask in product("01", repeat=2))
    for group, setting, mask in checks:
        circuit, measured = control_circuit(group, setting, mask, 0)
        state = Statevector.from_instruction(circuit.remove_final_measurements(inplace=False))
        probabilities = state.probabilities(qargs=list(measured))
        expected = (mask if group == "bypass" else setting).count("1") % 2
        good = sum(p for i,p in enumerate(probabilities) if i.bit_count()%2 == expected)
        if abs(good-1) > 1e-12:
            raise RuntimeError(f"Ideal readout or bypass control failed for {circuit.name}.")
    print("The frozen table and ideal readout and bypass controls passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("smoke", help="Check the circuits offline").set_defaults(run=smoke)
    submission = modes.add_parser("submit", help="Compile and submit the fixed confirmation")
    submission.add_argument("--dry-run", action="store_true", help="Compile with the live target")
    submission.set_defaults(run=submit)
    collection = modes.add_parser("collect", help="Collect and score the fixed confirmation")
    collection.add_argument("--timeout", type=int, default=900, help="Seconds to wait for IBM")
    collection.add_argument("--job-id", help="Recover an existing submitted job using its saved tag")
    collection.set_defaults(run=collect)
    for command in (submission, collection):
        command.add_argument("--account", default=ACCOUNT)
        command.add_argument("--run-dir", type=Path, default=RUN_DIR)
    args = parser.parse_args()
    if args.mode == "collect" and args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        args.run(args)
    except ImportError as exc:
        raise SystemExit(f"Missing {exc.name}. Activate the project's Qiskit environment.") from exc
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
