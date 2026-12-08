"""Fixed-layout witness circuits for the Marrakesh memory pilot."""

from math import asin, isfinite, lcm, pi, sqrt


BACKEND = "ibm_marrakesh"
LAYOUT = {"R": 0, "S": 1, "M": 2, "O": 3}
R, S, M, O = range(4)
TRANSFER, HOLD_NS = 0.65, 1000.0
START_HOLD, END_HOLD = "start_hold", "end_hold"
MASKS = ("00", "01", "10", "11")


def witness_circuit(basis: str, mask: str, hold_ticks: int):
    from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
    from qiskit.circuit.library import XXPlusYYGate

    measured = (R, O)
    circuit = QuantumCircuit(
        QuantumRegister(4, "q"), ClassicalRegister(2, "readout"), name=f"witness_{basis}_{mask}",
    )
    angle = asin(sqrt(TRANSFER))
    circuit.h(R)
    circuit.cx(R, S)
    circuit.append(XXPlusYYGate(2 * angle), [S, M])
    circuit.barrier(label=START_HOLD)
    if hold_ticks:
        circuit.delay(hold_ticks, range(4), unit="dt")
    circuit.barrier(label=END_HOLD)
    circuit.append(XXPlusYYGate(-2 * angle), [O, M])
    for qubit in measured:
        if basis == "Y":
            circuit.sdg(qubit)
        if basis in "XY":
            circuit.h(qubit)
    for qubit, bit in zip(measured, mask):
        if bit == "1":
            circuit.x(qubit)
    circuit.barrier(*measured)
    circuit.measure(measured, range(len(measured)))
    return circuit


def instruction_signature(circuit, instruction) -> tuple:
    op = instruction.operation
    return (
        op.name, op.label, tuple(op.params), getattr(op, "unit", None),
        tuple(circuit.find_bit(bit).index for bit in instruction.qubits),
        tuple(circuit.find_bit(bit).index for bit in instruction.clbits),
    )


def with_memory_phase(circuit, memory_index: int):
    from qiskit.circuit import CircuitInstruction
    from qiskit.circuit.library import RZGate

    positions = [i for i, inst in enumerate(circuit.data)
                 if inst.operation.name == "barrier" and inst.operation.label == END_HOLD]
    if len(positions) != 1:
        raise ValueError(f"{circuit.name} requires one end-of-hold barrier.")
    pos = positions[0] + 1
    shifted = circuit.copy(name=circuit.name + "_pi")
    shifted.data.insert(pos, CircuitInstruction(RZGate(pi), (shifted.qubits[memory_index],), ()))
    before = [instruction_signature(circuit, inst) for inst in circuit.data]
    after = [instruction_signature(shifted, inst) for inst in shifted.data]
    if after.pop(pos) != ("rz", None, (pi,), None, (memory_index,), ()) or after != before:
        raise ValueError(f"{circuit.name} and its phase control differ outside the memory rotation.")
    return shifted


def audit_compiled(circuit, hold_ticks: int) -> dict:
    qubit_r, qubit_s, qubit_m, qubit_o = LAYOUT.values()
    physical = set(LAYOUT.values())
    before_edges = {frozenset((qubit_r, qubit_s)), frozenset((qubit_s, qubit_m))}
    after_edges = {frozenset((qubit_m, qubit_o))}
    active_wires = {"before": {qubit_r, qubit_s, qubit_m}, "after": {qubit_r, qubit_m, qubit_o}}
    edges = {"before": set(), "after": set()}
    measurements, delays = {}, {}
    stage = "before"
    for inst in circuit.data:
        op = inst.operation
        qubits = {circuit.find_bit(bit).index for bit in inst.qubits}
        if qubits - physical:
            raise ValueError(f"{circuit.name} uses a qubit outside the matched layout.")
        if op.name == "barrier":
            if qubits == physical and op.label == START_HOLD and stage == "before":
                stage = "hold"
            elif qubits == physical and op.label == END_HOLD and stage == "hold":
                stage = "after"
            continue
        if stage == "hold":
            if op.name != "delay" or op.unit != "dt" or len(qubits) != 1:
                raise ValueError(f"{circuit.name} contains an operation during the hold.")
            qubit, = qubits
            delays[qubit] = delays.get(qubit, 0) + op.duration
            continue
        if op.name != "delay" and qubits - active_wires[stage]:
            raise ValueError(f"{circuit.name} acts on an unexpected qubit {stage} the hold.")
        if op.name == "measure":
            bit = circuit.find_bit(inst.clbits[0]).index
            if stage != "after" or bit in measurements:
                raise ValueError(f"{circuit.name} has an unexpected measurement.")
            measurements[bit], = qubits
        if len(qubits) >= 2:
            edges[stage].add(frozenset(qubits))

    if stage != "after" or delays != dict.fromkeys(physical, hold_ticks):
        raise ValueError(f"{circuit.name} has a changed hold.")
    if measurements != {0: qubit_r, 1: qubit_o} or edges != {"before": before_edges, "after": after_edges}:
        raise ValueError(f"{circuit.name} has a changed gate layout or measurement map.")
    return {"measurements": measurements, "native_operations": dict(circuit.count_ops())}


def prepare_hardware(backend):
    from qiskit.transpiler import generate_preset_pass_manager

    chain = tuple(LAYOUT.values())
    expected = {frozenset(edge) for edge in zip(chain, chain[1:])}
    coupling = backend.coupling_map
    if coupling is None or not expected <= {frozenset(edge) for edge in coupling.get_edges()}:
        raise ValueError("The current target does not provide the qualified R-S-M-O chain.")
    dt = backend.dt
    if dt is None or not isfinite(dt) or dt <= 0:
        raise ValueError("The current target did not report a usable clock period.")

    target = backend.target
    phase_qargs = (LAYOUT["M"],)
    if not target.instruction_supported(operation_name="rz", qargs=phase_qargs, parameters=[pi]):
        raise ValueError("The target must support a native Z rotation on M.")
    phase_properties = target["rz"].get(phase_qargs)
    phase_duration = None if phase_properties is None else phase_properties.duration
    if phase_duration is not None and phase_duration > 0:
        raise ValueError("The target reports a finite-duration Z rotation on M. This would change the timing.")
    step = lcm(target.granularity, target.pulse_alignment, target.acquire_alignment)
    hold_ticks = max(1, round(HOLD_NS * 1e-9 / (dt * step))) * step
    manager = generate_preset_pass_manager(
        backend=backend, optimization_level=0, initial_layout=list(chain),
        routing_method="none", seed_transpiler=0,
    )
    circuits, audit = {}, {}
    for basis in "XYZ":
        for mask in MASKS:
            original = manager.run(witness_circuit(basis, mask, hold_ticks))
            shifted = with_memory_phase(original, LAYOUT["M"])
            circuits[basis, mask] = (original, shifted)
            for circuit in (original, shifted):
                audit[circuit.name] = audit_compiled(circuit, hold_ticks)
    return circuits, audit, hold_ticks, dt, phase_duration
