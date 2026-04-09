"""approach_1_field_init.py — RFIM Monte Carlo with field-aligned spin initialization.

Runs the Metropolis algorithm on a 48×48 Random Field Ising Model (RFIM)
lattice where initial spins are set to the sign of the local quenched random
field (i.e. s_i(t=0) = sign(h_i)).  This initialization biases the system
toward the field-preferred ground state and tends to find deeper energy minima.

Multiple disorder realizations are simulated for several field strengths σ
(0.5, 1.0, 1.1).  Magnetization vs. temperature curves and final spin
configurations are saved as PNG files.

Usage
-----
    python approach_1_field_init.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numba import njit


# ── Simulation parameters ────────────────────────────────────────────────────
LATTICE_SIZE: int = 48
N_STEPS: int = 1_200_000
THERMALIZATION_STEPS: int = 200_000
DATA_FILE: str = "gaussian_data.xlsx"

# (sigma, [column indices]) — each column is one disorder realization
SIGMA_COLUMNS: list[tuple[float, list[int]]] = [
    (1.1, [50, 51, 52]),
    (1.0, [53, 54, 55]),
    (0.5, [56, 57, 58]),
]

T_RANGE_CRITICAL = np.linspace(2.0, 2.4, 80)
T_RANGE_NON_CRITICAL = np.concatenate(
    (np.linspace(1.0, 2.0, 90), np.linspace(2.4, 6.0, 45))
)
# ─────────────────────────────────────────────────────────────────────────────


@njit
def initialize_lattice(L: int, random_field: np.ndarray) -> np.ndarray:
    """Initialize spins aligned with the local random field.

    Each spin is set to +1 if the corresponding field value is positive and
    -1 if it is negative.  Ties (h_i = 0) are broken randomly.

    Args:
        L: Linear lattice size; the returned array has shape (L, L).
        random_field: Flat 1-D array of length L² containing quenched field
                      values h_i.  Index mapping: k = i * L + j.

    Returns:
        2-D integer array of shape (L, L) with values in {-1, +1}.
    """
    lattice = np.empty((L, L), dtype=np.int32)
    for i in range(L):
        for j in range(L):
            rf_value = random_field[i * L + j]
            if rf_value > 0:
                lattice[i, j] = 1
            elif rf_value < 0:
                lattice[i, j] = -1
            else:
                lattice[i, j] = 1 if np.random.rand() > 0.5 else -1
    return lattice


@njit
def calculate_energy(config: np.ndarray, L: int, random_field: np.ndarray) -> float:
    """Compute the total RFIM energy of a spin configuration.

    H = -J Σ_{⟨i,j⟩} s_i s_j  -  Σ_i h_i s_i,

    with J = 1 and periodic boundary conditions.  Exchange bonds are counted
    once (raw sum divided by 4; the factor of 2 from the /2 convention and the
    factor of 2 from double-counting cancel to give /4 here because each site's
    4 neighbors already include the bond from both sides).

    Args:
        config: 2-D spin array of shape (L, L) with values in {-1, +1}.
        L: Linear lattice size.
        random_field: Flat 1-D field array of length L².

    Returns:
        Total energy of the configuration in units of J.
    """
    E = 0.0
    for i in range(L):
        for j in range(L):
            spin = config[i, j]
            neighbors = (
                config[(i + 1) % L, j]
                + config[i, (j + 1) % L]
                + config[(i - 1) % L, j]
                + config[i, (j - 1) % L]
            )
            E -= spin * neighbors
            E -= random_field[i * L + j] * spin
    return E / 4.0


@njit
def calculate_magnetization(config: np.ndarray) -> float:
    """Compute the total (extensive) magnetization of a spin configuration.

    Args:
        config: 2-D spin array with values in {-1, +1}.

    Returns:
        Sum of all spins (not normalized by system size).
    """
    return np.sum(config)


@njit
def metropolis_step(
    config: np.ndarray,
    beta: float,
    L: int,
    random_field: np.ndarray,
) -> np.ndarray:
    """Perform one Monte Carlo sweep of the RFIM Metropolis algorithm.

    Attempts L² single-spin flip proposals, accepting each with the
    Metropolis probability min(1, exp(-ΔE · β)).

    Args:
        config: Current 2-D spin configuration, shape (L, L).
        beta: Inverse temperature 1/T (with k_B = J = 1).
        L: Linear lattice size.
        random_field: Flat 1-D field array of length L².

    Returns:
        Updated spin configuration (modified in-place by Numba).
    """
    for _ in range(L * L):
        x = np.random.randint(0, L)
        y = np.random.randint(0, L)
        spin = config[x, y]
        neighbors = (
            config[(x + 1) % L, y]
            + config[x, (y + 1) % L]
            + config[(x - 1) % L, y]
            + config[x, (y - 1) % L]
        )
        delta_E = 2 * spin * neighbors + 2 * random_field[x * L + y] * spin
        if delta_E < 0 or np.random.rand() < np.exp(-delta_E * beta):
            config[x, y] *= -1
    return config


def monte_carlo_collect_stats(
    L: int,
    T: float,
    n_steps: int,
    thermalization_steps: int,
    random_field: np.ndarray,
) -> tuple[float, float, float, float, np.ndarray]:
    """Thermalise the RFIM and collect thermodynamic observables.

    Args:
        L: Linear lattice size.
        T: Temperature (k_B = J = 1).
        n_steps: Total sweep count (thermalization + production).
        thermalization_steps: Number of warm-up sweeps to discard.
        random_field: Flat 1-D field array of length L².

    Returns:
        Tuple of (mean_energy_per_site, mean_|m|_per_site, specific_heat,
        susceptibility, final_config).  The final spin state is useful for
        visualising domain structures.
    """
    beta = 1.0 / T
    config = initialize_lattice(L, random_field)
    production_steps = n_steps - thermalization_steps

    for _ in range(thermalization_steps):
        config = metropolis_step(config, beta, L, random_field)

    energy_acc = np.zeros(production_steps)
    magnetization_acc = np.zeros(production_steps)

    for step in range(production_steps):
        config = metropolis_step(config, beta, L, random_field)
        energy_acc[step] = calculate_energy(config, L, random_field) / L**2
        magnetization_acc[step] = np.abs(calculate_magnetization(config)) / L**2

        if (step + 1) % 100_000 == 0:
            print(
                f"  Step {step + 1}/{production_steps} | T={T:.2f}"
                f" | <E>={np.mean(energy_acc[:step+1]):.4f}"
                f" | χ={np.var(magnetization_acc[:step+1]) / T * L**2:.4f}"
            )

    mean_energy = np.mean(energy_acc)
    mean_magnetization = np.mean(magnetization_acc)
    specific_heat = np.var(energy_acc) / T**2 * L**2
    susceptibility = np.var(magnetization_acc) / T * L**2

    return mean_energy, mean_magnetization, specific_heat, susceptibility, config


def monte_carlo_simulation(
    L: int,
    T: float,
    n_steps: int,
    thermalization_steps: int,
    random_field: np.ndarray,
) -> tuple[float, float, float, float, np.ndarray]:
    """Thin wrapper around :func:`monte_carlo_collect_stats`.

    Args:
        L: Linear lattice size.
        T: Temperature (k_B = J = 1).
        n_steps: Total sweep count (thermalization + production).
        thermalization_steps: Warm-up sweeps to discard.
        random_field: Flat 1-D quenched field array of length L².

    Returns:
        Same 5-tuple as :func:`monte_carlo_collect_stats`.
    """
    return monte_carlo_collect_stats(L, T, n_steps, thermalization_steps, random_field)


def run_simulation() -> None:
    """Execute the full temperature sweep for all σ values and save results."""
    random_field_data = pd.read_excel(DATA_FILE, header=None).values
    T_range = np.sort(np.concatenate((T_RANGE_NON_CRITICAL, T_RANGE_CRITICAL)))

    results: dict[tuple[float, int], dict] = {}

    for sigma, columns in SIGMA_COLUMNS:
        for col in columns:
            random_field_sigma = random_field_data[:, col] * sigma
            all_magnetization: list[float] = []

            for T in T_range:
                _, m, _, _, final_config = monte_carlo_simulation(
                    LATTICE_SIZE, T, N_STEPS, THERMALIZATION_STEPS,
                    random_field_sigma.flatten(),
                )
                all_magnetization.append(m)

            results[(sigma, col)] = {
                "magnetization": all_magnetization,
                "final_config": final_config,
            }
            print(f"Simulation completed: σ = {sigma}, col = {col}")

            plt.imshow(final_config, cmap="bwr", vmin=-1, vmax=1)
            plt.title(f"Final Spin Config (48×48) | σ={sigma}, col={col}, T={T_range[0]:.1f}")
            plt.colorbar()
            plt.tight_layout()
            plt.savefig(f"1_spin_config_sigma_{sigma}_col_{col}.png", dpi=150)
            plt.close()

    plt.figure()
    for sigma, columns in SIGMA_COLUMNS:
        for col in columns:
            plt.plot(T_range, results[(sigma, col)]["magnetization"], label=f"σ={sigma}, col={col}")

    plt.xlabel("Temperature (k_B T / J)")
    plt.ylabel("Magnetization ⟨|m|⟩")
    plt.title("RFIM Magnetization vs Temperature — Approach 1 (Field-Aligned Init)")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig("1_magnetization_v_temperature_sigma_comparison.png", dpi=150)
    plt.close()
    print("All plots saved.")


if __name__ == "__main__":
    run_simulation()
