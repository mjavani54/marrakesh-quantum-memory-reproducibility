# Circuit and acquisition scripts

These scripts preserve the acquisition logic used for the archived runs. The paper results can be reproduced offline with `python reproduce.py` from the repository root. For the statevector smoke checks or a separate hardware run, install the versions recorded by the submitted jobs.

```bash
python -m pip install -r hardware/requirements.txt
python hardware/quantum_memory_marrakesh_pilot.py smoke
python hardware/quantum_memory_marrakesh_dephasing.py smoke
python hardware/quantum_memory_marrakesh_retrieval_control.py smoke
python hardware/quantum_memory_marrakesh_confirm.py smoke
```

| Script | Role |
|---|---|
| `quantum_memory_readout_controls.py` | Prepare the six readout circuits and collect prepared-state error counts. |
| `quantum_memory_marrakesh_pilot.py` | Prepare and score the fixed-layout pilot with its frozen rejection table. |
| `quantum_memory_marrakesh_dephasing.py` | Prepare and score the paired late-phase intervention. |
| `quantum_memory_marrakesh_retrieval_control.py` | Prepare and score the matched early and late phase conditions. |
| `quantum_memory_marrakesh_confirm.py` | Interleave the readout, bypass, witness, and matched phase conditions for confirmation. |
| `marrakesh_circuits.py` | Shared logical circuits and compiled-circuit checks for the phase and confirmation jobs. |

To generate the pilot readout plan locally, use the following command from the root.

```bash
python hardware/quantum_memory_readout_controls.py plan --shots-per-state 5000 --output build/readout_plan
```

The four witness and phase scripts provide `submit --dry-run`, `submit`, and `collect` subcommands. Live operation uses a saved IBM Quantum account supplied through `--account` and needs access to the fixed Marrakesh layout. The dry-run mode queries the live backend target. Actual submission uses QPU time. Run `--help` on the relevant subcommand for its arguments, and use a separate `--run-dir` for new hardware acquisitions. The bundled cutoff files match the versions used for the archived pilot and confirmation.
