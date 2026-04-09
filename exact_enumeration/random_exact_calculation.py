"""random_exact_calculation.py — Exact energy enumeration for the RFIM (5×5 lattice).

Iterates over all 2²⁵ = 33,554,432 spin configurations of a 5×5 square
lattice with periodic boundary conditions in the presence of a quenched
Gaussian random field.  The disorder realization and field strength σ are
selected via command-line arguments.

The script prints statistical moments (mean, variance, skewness, excess
kurtosis) and tail probabilities to stdout, and saves an energy-distribution
histogram to a PNG file whose name encodes σ.

Usage
-----
    python random_exact_calculation.py                              # defaults
    python random_exact_calculation.py --sigma 1.0 --col 5         # custom params
    python random_exact_calculation.py --input my_fields.xlsx       # custom dataset
"""

import argparse

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from itertools import product
from scipy.stats import kurtosis, skew


# ── Physical / numerical constants ───────────────────────────────────────────
LATTICE_SIZE: int = 5       # linear dimension L
BIN_SIZE: float = 0.1       # histogram bin width (units of J)
TAIL_THRESHOLD: float = 20  # |E| cutoff for tail statistics
# ─────────────────────────────────────────────────────────────────────────────


def calculate_hamiltonian(spins: np.ndarray, random_field: np.ndarray) -> float:
    """Compute the RFIM Hamiltonian for a single spin configuration.

    H = -J Σ_{⟨i,j⟩} s_i s_j  -  Σ_i h_i s_i,

    with J = 1 and periodic boundary conditions.  Each exchange bond is
    counted once (raw sum divided by 2).  The random-field term is summed
    directly (no double-counting).

    Args:
        spins: Flat 1-D array of length L² with spin values in {-1, +1}.
               Index mapping: k = i * L + j.
        random_field: Flat 1-D array of length L² containing the quenched
                      field values h_i for each site.

    Returns:
        Total energy of the configuration in units of J.
    """
    energy = 0.0
    L = LATTICE_SIZE
    for i in range(L):
        for j in range(L):
            spin = spins[i * L + j]
            neighbors = (
                spins[((i + 1) % L) * L + j]
                + spins[((i - 1) % L) * L + j]
                + spins[i * L + (j + 1) % L]
                + spins[i * L + (j - 1) % L]
            )
            energy -= spin * (neighbors + random_field[i * L + j])
    return energy / 2.0


def energy_distribution(
    random_field: np.ndarray,
    sigma: float,
    bin_size: float = BIN_SIZE,
    tail_threshold: float = TAIL_THRESHOLD,
) -> None:
    """Enumerate all configurations and plot the RFIM energy distribution.

    Iterates over all 2^(L²) spin states, computes the energy for each using
    the supplied disorder realization, plots a histogram, and prints the
    statistical moments.

    Args:
        random_field: Pre-scaled 1-D field array (length L²), i.e. already
                      multiplied by σ.  Typically ``dataset[:, col] * sigma``.
        sigma: Field strength σ used *only* for labelling the output file and
               plot title.
        bin_size: Histogram bin width in units of J.
        tail_threshold: |E| value above which energies are classed as
                        tail events.

    Side effects:
        Saves ``sig_{sigma}_energy_dist_sing_realiz.png`` to the current
        working directory and prints statistics to stdout.
    """
    L = LATTICE_SIZE
    num_sites = L * L
    total_configs = 2 ** num_sites
    all_configs = product([-1, 1], repeat=num_sites)
    energies: list[float] = []

    print(f"Starting energy calculations for {total_configs:,} configurations (σ = {sigma}) ...")

    for count, config in enumerate(all_configs, start=1):
        energies.append(calculate_hamiltonian(np.array(config), random_field))
        if count % 10**5 == 0 or count == total_configs:
            print(f"  Processed {count:>12,} / {total_configs:,}")

    plt.figure()
    plt.hist(
        energies,
        bins=np.arange(min(energies), max(energies) + bin_size, bin_size),
        alpha=0.7,
        edgecolor="black",
    )
    plt.title(f"Energy Distribution — RFIM 5×5, σ = {sigma} (single realization)")
    plt.xlabel("Energy (J)")
    plt.ylabel("Number of Configurations")
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    out_fname = f"sig_{sigma}_energy_dist_sing_realiz.png"
    plt.savefig(out_fname, dpi=150)
    plt.close()
    print(f"Histogram saved to '{out_fname}'.")

    energies_arr = np.array(energies)
    tail_frac = np.sum(np.abs(energies_arr) > tail_threshold) / len(energies_arr)
    tail_abs = np.sum(np.abs(energies_arr) > tail_threshold) / total_configs

    print("\nStatistics for the RFIM Energy Distribution:")
    print(f"  Mean energy          : {np.mean(energies_arr):.10f} J")
    print(f"  Variance             : {np.var(energies_arr):.10f} J²")
    print(f"  Skewness             : {skew(energies_arr):.10f}")
    print(f"  Excess kurtosis      : {kurtosis(energies_arr, fisher=True):.10f}")
    print(f"  Tail fraction (|E| > {tail_threshold}): {tail_frac:.10%}")
    print(f"  Tail rel. frequency  : {tail_abs:.10%}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns:
        Parsed :class:`argparse.Namespace` with attributes ``input``,
        ``col``, and ``sigma``.
    """
    parser = argparse.ArgumentParser(
        description="Exact energy enumeration for the 2D Random Field Ising Model (5×5 lattice).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=str,
        default="gaussian_fields.xlsx",
        help="Path to the Gaussian random-field dataset (.xlsx).",
    )
    parser.add_argument(
        "--col",
        type=int,
        default=0,
        help="Column index (0-based) of the disorder realization to use.",
    )
    parser.add_argument(
        "--sigma",
        type=float,
        default=0.1,
        help="Field strength σ to scale the chosen realization by.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    random_field_data = pd.read_excel(args.input, header=None)
    field = random_field_data.iloc[:, args.col].values * args.sigma
    energy_distribution(field, sigma=args.sigma)
