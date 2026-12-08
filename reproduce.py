#!/usr/bin/env python3
"""Reproduce the Marrakesh paper results and figures from the archived files."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

from analysis.rebuild_hardware_figure import render_figure, verify, write_values


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ANALYSIS = ROOT / "analysis"


def verify_inputs():
    records = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for record in records:
        expected, name = record.split("  ", 1)
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name}. Use the archived file as supplied.")
    print(f"Verified {len(records)} input checksums.", flush=True)


def write_reproduction(destination):
    verify_inputs()
    subprocess.run(
        [sys.executable, str(ANALYSIS / "verify_marrakesh_cutoffs.py"), "--data", str(DATA)],
        check=True,
    )
    values = verify(DATA)

    with TemporaryDirectory(prefix="marrakesh-reproduction-") as working:
        stage = Path(working)
        figures = stage / "figures"
        figures.mkdir()
        write_values(stage / "Marrakesh_Hardware_Data.csv", values)
        render_figure(values, figures / "Fig3_Hardware_Results")
        subprocess.run(
            [sys.executable, str(ANALYSIS / "make_manuscript_figures.py"), "--output", str(figures)],
            check=True,
        )

        report = {name: value for name, value in values.items() if name != "jobs"}
        report["configuration"] = {
            key: values["jobs"][-1][key]
            for key in ("backend", "physical_layout", "transfer", "backend_dt_seconds",
                        "hold_ticks", "early_pulse_gap_ticks")
        }
        (stage / "verification_report.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

        for generated in stage.rglob("*"):
            if generated.is_file():
                published = destination / generated.relative_to(stage)
                published.parent.mkdir(parents=True, exist_ok=True)
                copyfile(generated, published)

    for label in ("pilot", "confirmation"):
        row = values[label]
        print(f"{label}: {row['witness_passes']:,}/{row['witness_shots']:,} passes, cutoff {row['cutoff']:,}.")
    residual_upper = values["confirmation_phase"]["absolute_upper"]
    print(f"Confirmation absolute residual upper bound: {100 * residual_upper:.3f} percentage points.")
    print(f"Reproduced results and figures in {destination}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "build",
                        help="Directory for regenerated results and figures (default: build/).")
    args = parser.parse_args()
    try:
        write_reproduction(args.output.resolve())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Reproduction failed: {exc}\n")


if __name__ == "__main__":
    main()
