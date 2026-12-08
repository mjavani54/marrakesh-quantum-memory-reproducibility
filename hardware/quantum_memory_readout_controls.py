#!/usr/bin/env python3
"""Prepare and collect the six readout controls used by the qualification script.

    python quantum_memory_readout_controls.py plan --shots-per-state 500

The plan and convert commands run locally with the Python standard library.
The optional submit and collect commands use the saved Qiskit Runtime account.
Submit creates one job with exactly six assignment-control circuits.
"""

import argparse
import csv
from datetime import datetime, timezone
from itertools import count
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile


ROLES = ("R", "S", "M", "O")
CONTROLS = (
    ("calibration", "0", ("O",)),
    ("calibration", "1", ("O",)),
    ("witness_parity", "00", ("R", "O")),
    ("witness_parity", "01", ("R", "O")),
    ("witness_parity", "10", ("R", "O")),
    ("witness_parity", "11", ("R", "O")),
)


def controls() -> list[dict]:
    return [
        {"id": f"{kind}_{state}", "readout": kind, "prepared": state, "roles": list(roles)}
        for kind, state, roles in CONTROLS
    ]


def qasm(control: dict) -> str:
    width = len(control["roles"])
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{width}];", f"creg readout[{width}];"]
    lines.extend(f"x q[{index}];" for index, bit in enumerate(control["prepared"]) if bit == "1")
    lines.append("barrier q;")
    lines.extend(f"measure q[{index}] -> readout[{index}];" for index in range(width))
    return "\n".join(lines) + "\n"


def write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def update_json(path: Path, data: dict) -> None:
    with NamedTemporaryFile(
        "w", encoding="utf-8", prefix=".job-", dir=path.parent, delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(data, handle, indent=2)
        handle.write("\n")
    temporary.replace(path)


def new_directory(base: Path) -> Path:
    candidate = base
    for suffix in count(2):
        try:
            candidate.mkdir(parents=True)
            return candidate
        except FileExistsError:
            candidate = base.with_name(f"{base.name}_{suffix}")


def positive_integer(text: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a positive integer") from exc
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def physical_layout(text: str) -> dict[str, int]:
    try:
        qubits = [int(piece.strip()) for piece in text.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("enter four physical qubit indices in R,S,M,O order") from exc
    if len(qubits) != 4 or len(set(qubits)) != 4 or min(qubits) < 0:
        raise argparse.ArgumentTypeError("enter four distinct nonnegative qubit indices in R,S,M,O order")
    return dict(zip(ROLES, qubits))


def plan(args: argparse.Namespace) -> None:
    folder = new_directory(args.output)
    assignments = controls()
    for control in assignments:
        (folder / f"{control['id']}.qasm").write_text(qasm(control), encoding="utf-8")
    payload = {
        "shots_per_state": args.shots_per_state,
        "total_readout_shots": len(assignments) * args.shots_per_state,
        "controls": assignments,
        "layout_order": list(ROLES),
    }
    write_json(folder / "readout_plan.json", payload)
    print(f"Prepared {len(assignments)} circuits with {payload['total_readout_shots']:,} total shots.")
    print(f"Plan written to {folder.resolve() / 'readout_plan.json'}")


def load_plan(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload["controls"] != controls():
        raise ValueError("The plan must contain the six readout controls in their original order.")
    shots = payload["shots_per_state"]
    if type(shots) is not int or shots < 1 or payload["total_readout_shots"] != len(controls()) * shots:
        raise ValueError("The plan's shot counts are inconsistent.")
    return payload


def error_count(raw: dict, prepared: str) -> tuple[int, int]:
    n = len(prepared)
    expected = prepared.count("1") % 2
    total = errors = 0
    for bitstring, count_value in raw.items():
        if len(bitstring) != n or set(bitstring) - {"0", "1"}:
            raise ValueError(f"Unexpected measurement label {bitstring!r} for a {n}-bit control.")
        if type(count_value) is not int or count_value < 0:
            raise ValueError("Measurement counts must be nonnegative integers.")
        total += count_value
        if bitstring.count("1") % 2 != expected:
            errors += count_value
    if total == 0:
        raise ValueError("Each control requires a positive shot count.")
    return total, errors


def aggregate(plan_data: dict, counts: dict) -> list[dict]:
    assignments = plan_data["controls"]
    if set(counts) != {control["id"] for control in assignments}:
        raise ValueError("Provide one raw count dictionary for each of the six circuit IDs.")
    rows = []
    for control in assignments:
        shots, errors = error_count(counts[control["id"]], control["prepared"])
        if shots != plan_data["shots_per_state"]:
            raise ValueError(f"{control['id']} returned {shots} shots, expected {plan_data['shots_per_state']}.")
        rows.append({
            "readout": control["readout"], "prepared": control["prepared"],
            "shots": shots, "errors": errors,
        })
    return rows


def save_counts(plan_data: dict, counts: dict, path: Path) -> None:
    rows = aggregate(plan_data, counts)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("readout", "prepared", "shots", "errors"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Readout counts written to {path.resolve()}")


def convert(args: argparse.Namespace) -> None:
    definition = load_plan(args.plan)
    counts = json.loads(args.raw_counts.read_text(encoding="utf-8"))
    save_counts(definition, counts, args.output or args.plan.parent / "readout_counts.csv")


def service(account: str | None, instance: str | None):
    try:
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError as exc:
        raise SystemExit("Install qiskit and qiskit-ibm-runtime for IBM job commands.") from exc
    options = {}
    if account:
        options["name"] = account
    if instance:
        options["instance"] = instance
    return QiskitRuntimeService(**options)


def verify_layout(backend, layout: dict[str, int]) -> None:
    if max(layout.values()) >= backend.num_qubits:
        raise ValueError("A qubit index lies outside the selected backend.")
    coupling = backend.coupling_map
    if coupling is None:
        return
    edges = {frozenset(edge) for edge in coupling.get_edges()}
    for left, right in zip(ROLES[:-1], ROLES[1:]):
        if frozenset((layout[left], layout[right])) not in edges:
            raise ValueError(f"Physical roles {left} and {right} must be adjacent on the backend.")


def native_circuits(backend, layout: dict[str, int], assignments: list[dict]):
    from qiskit import qasm2
    from qiskit.transpiler import generate_preset_pass_manager

    compiled = []
    for control in assignments:
        qubits = [layout[role] for role in control["roles"]]
        circuit = qasm2.loads(qasm(control))
        circuit.name = control["id"]
        manager = generate_preset_pass_manager(
            backend=backend, optimization_level=0, initial_layout=qubits, routing_method="none",
        )
        native = manager.run(circuit)
        measurements = {}
        for instruction in native.data:
            if instruction.operation.name == "measure":
                bit = native.find_bit(instruction.clbits[0]).index
                physical = native.find_bit(instruction.qubits[0]).index
                measurements[bit] = physical
        if measurements != dict(enumerate(qubits)):
            raise RuntimeError(f"Unexpected measurement mapping for {control['id']}.")
        compiled.append(native)
    return compiled


def submit(args: argparse.Namespace) -> None:
    definition = load_plan(args.plan)
    workspace = args.plan.parent
    record_path = workspace / "readout_job.json"
    if record_path.exists():
        raise ValueError(f"A submission record is already present at {record_path}.")
    runtime = service(args.account, args.instance)
    backend = runtime.backend(args.backend)
    verify_layout(backend, args.layout)
    compiled = native_circuits(backend, args.layout, definition["controls"])

    from qiskit_ibm_runtime import SamplerV2

    sampler = SamplerV2(mode=backend, options={
        "twirling": {"enable_gates": False, "enable_measure": False},
        "dynamical_decoupling": {"enable": False},
        "execution": {"init_qubits": True},
    })
    record = {
        "status": "submission_started",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "backend": args.backend,
        "physical_layout": args.layout,
        "plan": definition,
    }
    write_json(record_path, record)
    print(f"Submitting {definition['total_readout_shots']:,} readout-control shots to {args.backend}.", flush=True)
    try:
        job = sampler.run(compiled, shots=definition["shots_per_state"])
    except Exception:
        print(f"Check IBM Quantum jobs before retrying. Submission record: {record_path}", file=sys.stderr)
        raise
    job_id = job.job_id()
    print(f"IBM job ID {job_id}", flush=True)
    update_json(record_path, {**record, "status": "submitted", "job_id": job_id})
    print(f"Job record written to {record_path.resolve()}")


def collect(args: argparse.Namespace) -> None:
    record = json.loads(args.job_file.read_text(encoding="utf-8"))
    job_id = record.get("job_id")
    if not job_id:
        raise ValueError("The record has no job ID. Check the IBM job list for the submission.")
    definition = record["plan"]
    if definition["controls"] != controls():
        raise ValueError("The job record does not match the six readout controls.")
    runtime = service(args.account, args.instance)
    result = runtime.job(job_id).result(timeout=args.timeout)
    if len(result) != len(definition["controls"]):
        raise RuntimeError("The job returned an unexpected number of circuit results.")
    counts = {
        control["id"]: pub.data.readout.get_counts()
        for control, pub in zip(definition["controls"], result)
    }
    save_counts(definition, counts, args.output or args.job_file.parent / "readout_counts.csv")


def main() -> None:
    root = Path(__file__).resolve().parent
    default_plan = root / "readout_control_plan" / "readout_plan.json"
    parser = argparse.ArgumentParser(description="Prepare and collect six readout assignment controls.")
    modes = parser.add_subparsers(required=True)

    local = modes.add_parser("plan", help="Write the six circuits locally")
    local.add_argument("--shots-per-state", type=positive_integer, required=True)
    local.add_argument("--output", type=Path, default=default_plan.parent)
    local.set_defaults(run=plan)

    conversion = modes.add_parser("convert", help="Convert raw counts supplied as a local JSON file")
    conversion.add_argument("raw_counts", type=Path, help="Count dictionaries keyed by circuit ID")
    conversion.add_argument("--plan", type=Path, default=default_plan)
    conversion.add_argument("--output", type=Path)
    conversion.set_defaults(run=convert)

    submission = modes.add_parser("submit", help="Submit one readout-control job to IBM Quantum")
    submission.add_argument("--backend", required=True)
    submission.add_argument("--layout", type=physical_layout, required=True, help="Physical indices in R,S,M,O order")
    submission.add_argument("--plan", type=Path, default=default_plan)
    submission.set_defaults(run=submit)

    collection = modes.add_parser("collect", help="Fetch the completed job and write readout counts")
    collection.add_argument("--job-file", type=Path, default=default_plan.parent / "readout_job.json")
    collection.add_argument("--timeout", type=positive_integer, default=30)
    collection.add_argument("--output", type=Path)
    collection.set_defaults(run=collect)
    for command in (submission, collection):
        command.add_argument("--account", help="Name of a saved Qiskit Runtime account")
        command.add_argument("--instance", help="Optional IBM Quantum instance CRN")

    args = parser.parse_args()
    try:
        args.run(args)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
