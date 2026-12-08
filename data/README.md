# Experimental records

All four witness and phase jobs used physical qubits $0,1,2,3$ for $R,S,M,O$ on `ibm_marrakesh`. The programmed hold was 250 device ticks at 4 ns per tick. Each archive carries an original job identifier and the assigned circuit order.

| Archive | Submitted shots | Scored shots | Raw record alignment |
|---|---:|---:|---|
| `marrakesh_pilot_run_v2.zip` | 4,958 | 4,500 | Align `bitstrings_by_block` with `shot_blocks` and the indexed `variants`. |
| `marrakesh_dephasing_run.zip` | 6,144 | 6,144 | Align `bitstrings_by_pub` with the two circuit slots in each recorded pair. |
| `marrakesh_retrieval_control_run.zip` | 18,432 | 18,432 | Align `bitstrings_by_pub` with the six condition slots in each recorded block. |
| `marrakesh_confirm_run.zip` | 26,240 | 26,004 | Align `bitstrings_by_pub` with the submitted `plan` and its `retrieval_blocks`. |

The archives contain the original `*_job.json`, `*_bitstrings.json`, `*_summary.json`, and `submitted_circuits.qpy` files. The pilot and confirmation additionally contain their frozen decision tables. The confirmation includes its associated size certificate. The ZIP containers omit workstation metadata entries. The recorded data, compiled circuit bytes, and cutoff payload bytes are preserved.

In the two-qubit circuits the output $O$ occupies the left bit of the displayed string and the reference $R$ the right bit. The analysis decodes each final mask in the recorded setting. Even parity passes for $XX$ and $ZZ$, and odd parity passes for $YY$. The idle calibration counts decoded ones on $O$. The pilot and confirmation files also retain the unscored padding shots and the recorded prefix lengths used in scoring.

`pilot_readout_counts.csv` contains the six prepared-state error counts used to qualify the pilot table, with 5,000 shots per state. Its corresponding plan, job record, and logical QASM circuits are in `pilot_readout_plan/`. The pilot qualification record supplies aggregated counts. The confirmation archive includes the individual bitstrings for its own six readout controls.

The root-level [`SHA256SUMS`](../SHA256SUMS) covers the released input archives, the pilot readout records, and the frozen cutoff files used by the acquisition scripts. The replay also verifies each compiled QPY circuit archive against the digest in its job record. The [numeric results CSV](../results/Marrakesh_Hardware_Data.csv) stores rates as proportions and contrasts as differences in pass probability.
