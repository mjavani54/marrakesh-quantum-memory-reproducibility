#!/usr/bin/env python3
"""Regenerate and verify the two frozen Marrakesh cutoff tables locally.

The check compares regenerated tables with the original archives in memory.
"""

from argparse import ArgumentParser
from math import isclose
from pathlib import Path

import numpy as np
from scipy.stats import binom

from rebuild_hardware_figure import pilot_readout, read_archive, witness_metrics


PARTITIONS = 512
READOUT_ALLOWANCE = 0.01
CLASSICAL_SIZE_BUDGET = 0.04
NUMERICAL_ALLOWANCE = 1e-12


def regenerate_cutoffs(calibration_shots, witness_shots, calibration_lower, parity_lower):
    """Recreate the monotone rule and certify its size over the modeled null."""
    gain = 1.0 - 2.0 * calibration_lower
    saturation = calibration_lower + gain / 4.0
    grid = np.linspace(calibration_lower, saturation, PARTITIONS + 1)
    calibration_counts = np.arange(calibration_shots + 1)
    mass_at_left = binom.pmf(calibration_counts, calibration_shots, grid[:-1, None])

    def pass_envelope(raw_one_probability):
        excitation = np.clip((raw_one_probability - calibration_lower) / gain, 0.0, 0.25)
        ideal_pass = (2.0 + 4.0 * excitation) / 3.0
        return parity_lower + (1.0 - 2.0 * parity_lower) * ideal_pass

    null_at_right = pass_envelope(grid[1:])[:, None]
    proxy = np.clip(calibration_counts / calibration_shots, calibration_lower, saturation)
    center = pass_envelope(proxy)
    slope = 4.0 * (1.0 - 2.0 * parity_lower) / (3.0 * gain)
    scale = np.sqrt(center * (1.0 - center) / witness_shots
                    + slope**2 * proxy * (1.0 - proxy) / calibration_shots)

    def candidate(multiplier):
        counts = np.floor(witness_shots * (center + multiplier * scale)) + 1
        table = np.maximum.accumulate(np.minimum(counts, witness_shots + 1)).astype(int)
        if np.all(table > witness_shots):
            return table, 0.0
        tails = binom.sf(table[None, :] - 1, witness_shots, null_at_right)
        size = float(np.max(np.sum(mass_at_left * tails, axis=1)))
        return table, min(1.0, size + NUMERICAL_ALLOWANCE)

    lower, upper = 0.0, 5.0
    table, size = candidate(upper)
    while size > CLASSICAL_SIZE_BUDGET:
        upper *= 2
        table, size = candidate(upper)
    for _ in range(30):
        middle = (lower + upper) / 2
        trial_table, trial_size = candidate(middle)
        if trial_size <= CLASSICAL_SIZE_BUDGET:
            upper, table, size = middle, trial_table, trial_size
        else:
            lower = middle
    return table, size + READOUT_ALLOWANCE


def verify_run(data_dir, prefix, readout_lower):
    """Compare the regenerated table and modeled size with the archived run."""
    if prefix == 'pilot':
        job, _, scores, files = read_archive(data_dir / 'marrakesh_pilot_run_v2.zip', prefix)
        table_name = 'qualified_rejection_thresholds.csv'
        digest = job['cutoff_table_sha256']
        archived_size = scores['modeled_false_positive_upper_bound']
    else:
        job, _, summary, files = read_archive(data_dir / 'marrakesh_confirm_run.zip', prefix)
        table_name = 'confirmatory_cutoffs.csv'
        digest = job['thresholds']['cutoff_sha256']
        scores = summary['witness']
        archived_size = scores['modeled_false_positive_upper']

    calibration_shots = scores['calibration_shots']
    witness_shots = scores['witness_shots']
    metrics, archived = witness_metrics(scores['calibration_ones'], calibration_shots,
                                        scores['witness_passes'], witness_shots,
                                        files[table_name], digest)
    regenerated, size = regenerate_cutoffs(calibration_shots, witness_shots, *readout_lower)
    differences = np.flatnonzero(regenerated != archived)
    if differences.size:
        index = differences[0]
        raise ValueError(f'{prefix} differs at calibration count {index}: '
                         f'regenerated {regenerated[index]}, archived {archived[index]}.')
    if not isclose(size, archived_size, rel_tol=0.0, abs_tol=1e-11):
        raise ValueError(f'{prefix} size bound {size} differs from the archived {archived_size}.')
    label = 'confirmation' if prefix == 'confirm' else prefix
    print(f'{label}: {len(regenerated):,} cutoff rows match, '
          f'observed-count cutoff {metrics["cutoff"]:,}, modeled size bound {size:.6%}.')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[1] / 'data',
                        help='Directory containing the original hardware archives.')
    args = parser.parse_args()
    intervals = pilot_readout(args.data / 'pilot_readout_counts.csv')
    verify_run(args.data, 'pilot', (intervals['calibration'][0], intervals['witness_parity'][0]))
    verify_run(args.data, 'confirm', (0.0, 0.0))


if __name__ == '__main__':
    main()
