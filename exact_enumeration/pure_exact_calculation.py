"""pure_exact_calculation.py — Exact energy enumeration for the pure 2D Ising model.

Iterates over all 2²⁵ = 33,554,432 spin configurations of a 5×5 square
lattice with periodic boundary conditions to obtain the exact energy density
of states.  Statistical moments (mean, variance, skewness, excess kurtosis)
and tail probabilities are printed to stdout.  A histogram of the energy
distribution is saved to ``pure_energy_distribution.png``.

Usage
-----
    python pure_exact_calculation.py

Note
----
This script is computationally intensive and may take several minutes to
complete even on modern hardware, as the inner loop is pure Python.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from itertools import product
from scipy.stats import kurtosis, skew


# ── Physical / numerical constants ───────────────────────────────────────────
LATTICE_SIZE: int = 5          # linear dimension L of the square lattice
BIN_SIZE: float = 0.1          # histogram bin width in units of J
TAIL_THRESHOLD: float = 20.0   # |E| cutoff for tail-contribution statistics
SAMPLE_INTERVAL: int = 100_000 # how often to record a config index for the Excel output
# ─────────────────────────────────────────────────────────────────────────────


def calculate_pure_hamiltonian(spins: np.ndarray) -> float:
    """Calculate the Hamiltonian for a pure 2D Ising configuration (no random field).

    The Hamiltonian is H = -J Σ_{⟨i,j⟩} s_i s_j with J = 1 and periodic
    boundary conditions.  Spins are supplied as a flat array of length L².

    Args:
        spins: 1-D integer array of length L² with values in {-1, +1}.
               The mapping from 2-D indices (i, j) to flat index is
               ``k = i * L + j``.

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
            energy -= spin * neighbors
    return energy / 2.0  # each bond counted twice → divide by 2


def save_energy_values_and_plot_histogram(
    bin_size: float = BIN_SIZE,
    tail_threshold: float = TAIL_THRESHOLD,
) -> None:
    """Enumerate all 2^(L²) configurations, plot the energy histogram, and print statistics.

    Iterates through every possible spin configuration of the L×L lattice,
    accumulates energies, saves a periodically-sampled subset to Excel for
    lightweight inspection, and produces a histogram plot.

    Args:
        bin_size: Width of each histogram bin in units of J.
        tail_threshold: |E| value above which a configuration is counted as
                        a tail event.

    Side effects:
        Writes ``sampled_energy_values.xlsx`` (every ``SAMPLE_INTERVAL``-th
        energy value with its configuration index) and saves
        ``pure_energy_distribution.png`` to the current working directory.
        Prints progress and statistics to stdout.
    """
    L = LATTICE_SIZE
    num_sites = L * L
    total_configs = 2 ** num_sites
    all_configs = product([-1, 1], repeat=num_sites)

    energies: list[float] = []
    sampled_energies: list[tuple[int, float]] = []

    print(f"Computing energies for all 2^{num_sites} = {total_configs:,} configurations ...")

    for count, config in enumerate(all_configs, start=1):
        energy = calculate_pure_hamiltonian(np.array(config))
        energies.append(energy)

        if count % SAMPLE_INTERVAL == 0:
            sampled_energies.append((count, energy))

        if count % (total_configs // 10) == 0 or count == total_configs:
            pct = count / total_configs * 100
            print(f"  Processed {count:>12,} / {total_configs:,}  ({pct:.0f}%)")

    df = pd.DataFrame(sampled_energies, columns=["Configuration Index", "Energy"])
    df.to_excel("sampled_energy_values.xlsx", index=False)
    print("Sampled energy values saved to 'sampled_energy_values.xlsx'.")

    plt.figure()
    plt.hist(
        energies,
        bins=np.arange(min(energies), max(energies) + bin_size, bin_size),
        alpha=0.7,
        edgecolor="black",
    )
    plt.title("Energy Distribution — Pure 2D Ising Model (5×5)")
    plt.xlabel("Energy (J)")
    plt.ylabel("Number of Configurations")
    plt.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig("pure_energy_distribution.png", dpi=150)
    print("Energy distribution histogram saved to 'pure_energy_distribution.png'.")

    energies_arr = np.array(energies)
    mean_e = np.mean(energies_arr)
    var_e = np.var(energies_arr)
    skew_e = skew(energies_arr)
    kurt_e = kurtosis(energies_arr, fisher=True)
    tail_frac = np.sum(np.abs(energies_arr) > tail_threshold) / len(energies_arr)
    tail_abs = np.sum(np.abs(energies_arr) > tail_threshold) / total_configs

    print("\nStatistics for the Pure Energy Distribution:")
    print(f"  Mean energy          : {mean_e:.10f} J")
    print(f"  Variance             : {var_e:.10f} J²")
    print(f"  Skewness             : {skew_e:.10f}")
    print(f"  Excess kurtosis      : {kurt_e:.10f}")
    print(f"  Tail fraction (|E| > {tail_threshold}): {tail_frac:.10%}")
    print(f"  Tail rel. frequency  : {tail_abs:.10%}")


if __name__ == "__main__":
    save_energy_values_and_plot_histogram(bin_size=BIN_SIZE, tail_threshold=TAIL_THRESHOLD)
