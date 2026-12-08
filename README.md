# Calibrating a fresh-output witness of quantum memory against local bypass

Reproducibility files for a four-qubit write–hold–retrieve experiment on `ibm_marrakesh`. The analysis tests a classical record with an allowed fixed local bypass. It combines an idle-bypass calibration with a Bell-parity witness and checks phase sensitivity with matched interventions on the memory qubit. The physical layout was $(R,S,M,O)=(0,1,2,3)$, with a 1 µs hold and a nominal excitation-transfer probability of 0.65 in each exchange.

## Reproduce the paper

The offline analysis uses the archived data in this repository. The replay was verified with Python 3.12, NumPy 2.3.5, SciPy 1.17.0, and Matplotlib 3.10.8. Run them from the repository root in WSL, Linux, or macOS.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

The command checks the recorded input hashes, regenerates all 1,501 rows of each frozen cutoff table, decodes the four shot archives, and rebuilds the four manuscript figures in `build/figures/`. It writes the derived values to `build/Marrakesh_Hardware_Data.csv` and a detailed results report to `build/verification_report.json`. Use `python reproduce.py --output my_results` to choose another output directory. The replay uses local files and does not require IBM Runtime access.

| Run | Decoded bypass ones | Witness passes | Frozen cutoff | Modeled false-rejection bound (rounded) |
|---|---:|---:|---:|---:|
| Pilot | 8 / 1,500 | 2,264 / 3,000 | 2,038 | 4.986961% |
| Confirmation | 5 / 1,500 | 2,250 / 3,000 | 2,062 | 4.997594% |

The separate late-phase experiment gave a one-sided paired randomization probability of $2^{-32}$ under the sharp no-phase-effect null. The confirmation met all five criteria. The simultaneous 95% upper bound on its absolute early-dephased residual was 3.52 percentage points as reported in the manuscript.

## Repository contents

| Path | Contents |
|---|---|
| [`data/`](data/README.md) | Four raw shot archives with compiled QPY circuits and the prepared-state readout calibration record |
| [`analysis/`](analysis/) | Archived-shot decoding, cutoff-table regeneration, and figure drawing |
| [`hardware/`](hardware/README.md) | Circuit preparation and IBM Runtime acquisition scripts used in the study |
| [`figures/`](figures/) | Manuscript figures and their [captions](figures/captions.md) |
| [`results/`](results/) | CSV used for the manuscript's reported hardware values |
| [`paper/`](paper/data_and_code_availability.md) | Data and code availability text for the manuscript |

The bounds depend on the specified local-bypass factorization, transfer of the idle calibration to the witness circuit, the effective measurement model, and the shot-sampling assumptions in Methods. The confirmation used fresh shots on the same layout. The residual interval concerns the matched early-dephasing control under the independent-shot analysis.

## Cite this research

Use the paper title above when citing the study. For the manuscript's availability statement, cite the GitHub release or the specific commit used for the paper. Fill in its actual URL in the [statement](paper/data_and_code_availability.md).
